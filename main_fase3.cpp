#include <omp.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <ctime>
#include <iomanip>

using namespace std;
using Histogram = unordered_map<string, uint64_t>;

// Normalize and tokenize ASCII English letters.
vector<string> tokenize(const string& text) {
    vector<string> words;
    string word;
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') {
            word += c - 'A' + 'a';
        } else if (c >= 'a' && c <= 'z') {
            word += c;
        } else if (!word.empty()) {
            words.push_back(word);
            word.clear();
        }
    }
    if (!word.empty()) words.push_back(word);
    return words;
}

// Count character n-grams within each word.
Histogram countCharNgrams(const vector<string>& words, size_t n) {
    Histogram histogram;
    if (n == 0) return histogram;
    for (const string& word : words) {
        if (word.size() < n) continue;
        for (size_t i = 0; i <= word.size() - n; i++) {
            string gram = word.substr(i, n);
            histogram[gram]++;
        }
    }
    return histogram;
}

// Count word n-grams across consecutive tokens.
Histogram countWordNgrams(const vector<string>& words, size_t n) {
    Histogram histogram;
    if (n == 0 || words.size() < n) return histogram;
    for (size_t i = 0; i <= words.size() - n; i++) {
        string gram = words[i];
        for (size_t j = 1; j < n; j++) {
            gram += " " + words[i + j];
        }
        histogram[gram]++;
    }
    return histogram;
}

// Count character n-grams using a shared histogram.
Histogram countCharParallel(const vector<string>& words, size_t n) {
    Histogram histogram;
    if (n == 0) return histogram;
    #pragma omp parallel for schedule(runtime)
    for (long long k = 0; k < (long long)words.size(); k++) {
        const string& word = words[k];
        if (word.size() < n) continue;
        for (size_t i = 0; i <= word.size() - n; i++) {
            string gram = word.substr(i, n);
            #pragma omp critical
            histogram[gram]++;
        }
    }
    return histogram;
}

// Count word n-grams using a shared histogram.
Histogram countWordParallel(const vector<string>& words, size_t n) {
    Histogram histogram;
    if (n == 0 || words.size() < n) return histogram;
    long long limit = words.size() - n + 1;
    #pragma omp parallel for schedule(runtime)
    for (long long i = 0; i < limit; i++) {
        string gram = words[i];
        for (size_t j = 1; j < n; j++)
            gram += " " + words[i + j];
        #pragma omp critical
        histogram[gram]++;
    }
    return histogram;
}

// Measure one version and check every result against the sequential reference.
double benchmark(const vector<string>& words, size_t n, bool characters,
                 bool parallel, int repetitions, const Histogram& reference,
                 const string& name, ofstream& csv) {
    auto count = characters ? countCharNgrams : countWordNgrams;
    if (parallel) count = characters ? countCharParallel : countWordParallel;
    int threads = parallel ? omp_get_max_threads() : 1;
    string version = parallel ? "parallel" : "sequential";
    for (int i = 0; i < 2; i++)
        if (count(words, n) != reference) return -1;

    vector<double> times;
    double cpuTotal = 0;
    for (int i = 0; i < repetitions; i++) {
        clock_t cpuStart = clock();
        double start = omp_get_wtime();
        Histogram result = count(words, n);
        double elapsed = omp_get_wtime() - start;
        cpuTotal += double(clock() - cpuStart) / CLOCKS_PER_SEC;
        if (result != reference) return -1;
        times.push_back(elapsed);
    }
    double mean = accumulate(times.begin(), times.end(), 0.0) / repetitions;
    double variance = 0;
    for (double t : times) variance += (t - mean) * (t - mean);
    sort(times.begin(), times.end());
    double median = (times[(repetitions - 1) / 2] + times[repetitions / 2]) / 2;
    uint64_t total = 0;
    for (const auto& entry : reference) total += entry.second;
    csv << name << ',' << version << ',' << threads << ',' << mean << ','
        << sqrt(variance / (repetitions - 1)) << ',' << times.front() << ','
        << times.back() << ',' << median << ',' << cpuTotal / repetitions
        << ',' << total << ',' << reference.size();
    return mean;
}

int main() {
    int copies = 10000;
    int repetitions = 5;
    omp_set_dynamic(0);
    omp_set_schedule(omp_sched_static, 0);

    ifstream file("input.txt");
    if (!file.is_open()) {
        cerr << "Cannot open input.txt\n";
        return 1;
    }
    stringstream buffer;
    buffer << file.rdbuf();
    file.close();
    vector<string> base = tokenize(buffer.str()), words;
    for (int i = 0; i < copies; i++)
        words.insert(words.end(), base.begin(), base.end());

    ofstream csv("results.csv");
    if (!csv.is_open()) {
        cerr << "Cannot open results.csv\n";
        return 1;
    }
    csv << setprecision(12);
    csv << "algorithm,version,threads,mean_s,std_s,min_s,max_s,median_s,cpu_mean_s,total,distinct,speedup,efficiency\n";
    for (bool characters : {true, false}) {
        for (int n : {2, 3}) {
            string name = string(characters ? "char_" : "word_") +
                          (n == 2 ? "bigrams" : "trigrams");
            Histogram reference = characters ? countCharNgrams(words, n)
                                             : countWordNgrams(words, n);
            double seq = benchmark(words, n, characters, false, repetitions, reference, name, csv);
            if (seq <= 0) { cerr << "Benchmark failed\n"; return 1; }
            csv << ",1,1\n";
            for (int threads : {1, 2, 4}) {
                omp_set_num_threads(threads);
                double par = benchmark(words, n, characters, true, repetitions, reference, name, csv);
                if (par <= 0) { cerr << "Benchmark failed\n"; return 1; }
                double speedup = seq / par;
                csv << ',' << speedup << ',' << speedup / threads << '\n';
                cout << name << " | " << threads << " threads | speedup: " << speedup << '\n';
            }
        }
    }
    csv.close();
    cout << "All histograms match.\n";
    return 0;
}
