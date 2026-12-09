#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <chrono>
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

// Print histogram.
void printHistogram(const Histogram& histogram) {
    for (const auto& entry : histogram) {
        cout << entry.first << ": " << entry.second << '\n';
    }
}

// Measure one algorithm, excluding file access and validation.
void benchmark(const vector<string>& words, size_t n, bool characters,
               int repetitions, ofstream& csv) {
    string name = (characters ? "char_" : "word_");
    name += (n == 2 ? "bigrams" : "trigrams");
    auto count = characters ? countCharNgrams : countWordNgrams;

    Histogram reference = count(words, n); // Warm-up 1
    if (count(words, n) != reference) {    // Warm-up 2
        cerr << "Warm-up mismatch\n";
        return;
    }

    vector<double> times;
    double cpuTotal = 0;
    for (int i = 0; i < repetitions; i++) {
        clock_t cpuStart = clock();
        auto start = chrono::steady_clock::now();
        Histogram result = count(words, n);
        double elapsed = chrono::duration<double>(
            chrono::steady_clock::now() - start).count();
        cpuTotal += double(clock() - cpuStart) / CLOCKS_PER_SEC;

        if (result != reference) {
            cerr << "Histogram mismatch\n";
            return;
        }
        times.push_back(elapsed);
        cout << name << " run " << i + 1 << ": " << elapsed << " s\n";
    }

    double mean = accumulate(times.begin(), times.end(), 0.0) / repetitions;
    double variance = 0;
    for (double t : times) variance += (t - mean) * (t - mean);
    double sd = sqrt(variance / (repetitions - 1));
    sort(times.begin(), times.end());
    double median = (times[(repetitions - 1) / 2] + times[repetitions / 2]) / 2;

    uint64_t total = 0;
    for (const auto& entry : reference) total += entry.second;
    cout << "Mean: " << mean << " s | Total: " << total << '\n';
    if (words.size() <= 20) printHistogram(reference);
    csv << name << ',' << mean << ',' << sd << ',' << times.front()
        << ',' << times.back() << ',' << median << ','
        << cpuTotal / repetitions << ',' << total << ',' << reference.size() << '\n';
}

int main() {
    int copies = 10000;
    int repetitions = 5;

    ifstream file("input.txt");
    if (!file) {
        cerr << "Cannot open input.txt\n";
        return 1;
    }
    stringstream buffer;
    buffer << file.rdbuf();
    file.close();
    vector<string> base = tokenize(buffer.str());
    vector<string> words;
    for (int i = 0; i < copies; i++)
        words.insert(words.end(), base.begin(), base.end());

    ofstream csv("results.csv");
    if (!csv) return 1;
    csv << setprecision(12);
    csv << "algorithm,mean_s,std_s,min_s,max_s,median_s,cpu_mean_s,total,distinct\n";
    cout << "Words: " << words.size() << '\n';

    benchmark(words, 2, true, repetitions, csv);
    benchmark(words, 3, true, repetitions, csv);
    benchmark(words, 2, false, repetitions, csv);
    benchmark(words, 3, false, repetitions, csv);
    csv.close();
    return 0;
}
