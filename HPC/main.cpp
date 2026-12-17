#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

typedef pair<double, double> TimePair;

string EXE_DIR;
fs::path IN_DIR, OUT_DIR;

vector<string> split(const string& line)
{
    vector<string> parts;
    string item;
    stringstream ss(line);
    while (getline(ss, item, ',')) parts.push_back(item);
    return parts;
}

void run(const string& command)
{
    cout << "> " << command << endl;
    if (system(("\"" + command + "\"").c_str()) != 0) {
        cout << "Command failed, stopping." << endl;
        exit(-1);
    }
}

string commonArgs()
{
    return " --in=\"" + IN_DIR.generic_string() + "\" --out=\"" + OUT_DIR.generic_string() + "\"";
}

TimePair readSequentialTotals(const fs::path& path)
{
    ifstream file(path);
    string line;
    double filter = -1, entire = -1;
    while (getline(file, line)) {
        vector<string> f = split(line);
        if (f.size() >= 4 && f[0] == "TOTAL_FILTER_ONLY") filter = stod(f[3]);
        if (f.size() >= 4 && f[0] == "TOTAL_ENTIRE_PROCESS") entire = stod(f[3]);
    }
    if (filter < 0 || entire < 0) { cout << "Totals missing in " << path << endl; exit(-1); }
    return { filter, entire };
}

map<int, TimePair> readSummary(const fs::path& path)
{
    map<int, TimePair> result;
    ifstream file(path);
    string line;
    getline(file, line);
    while (getline(file, line)) {
        vector<string> f = split(line);
        if (f.size() >= 3) result[stoi(f[0])] = { stod(f[1]), stod(f[2]) };
    }
    return result;
}

TimePair need(const map<int, TimePair>& m, int n, const string& what)
{
    auto it = m.find(n);
    if (it == m.end() || it->second.first <= 0) {
        cout << "Missing/invalid " << what << " entry for " << n << " workers" << endl;
        exit(-1);
    }
    return it->second;
}

map<pair<int, int>, pair<int, double>> readPerSize(const fs::path& path)
{
    map<pair<int, int>, pair<int, double>> r;
    ifstream file(path);
    string line;
    getline(file, line);
    while (getline(file, line)) {
        vector<string> f = split(line);
        if (f.size() < 4 || f[0].rfind("TOTAL", 0) == 0 || f[1].empty()) continue;
        auto& e = r[{ stoi(f[1]), stoi(f[2]) }];
        e.first++;
        e.second += stod(f[3]);
    }
    return r;
}

void compareOutputs(const fs::path& refDir, const fs::path& testDir, const string& label)
{
    int checked = 0, failed = 0;
    for (const auto& f : fs::directory_iterator(refDir)) {
        if (f.path().extension() != ".png") continue;
        const string name = f.path().filename().string();
        cv::Mat a = cv::imread((refDir / name).string(), cv::IMREAD_UNCHANGED);
        cv::Mat b = cv::imread((testDir / name).string(), cv::IMREAD_UNCHANGED);
        checked++;
        if (a.empty() || b.empty() || a.size() != b.size() || a.type() != b.type() ||
            cv::norm(a, b, cv::NORM_INF) != 0) {
            cout << "MISMATCH (" << label << "): " << name << endl;
            failed++;
        }
    }
    cout << label << ": " << checked - failed << "/" << checked << " images match" << endl;
    if (failed) cout << "!!! " << label << " FAILED VALIDATION" << endl;
}

int main(int argc, char** argv)
{
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    const fs::path exeDir = fs::absolute(fs::path(argv[0])).parent_path();
    const fs::path rootDir = exeDir.parent_path().parent_path();
    EXE_DIR = exeDir.generic_string() + "/";
    IN_DIR = argc > 1 ? fs::absolute(argv[1]) : rootDir / "images";
    OUT_DIR = argc > 2 ? fs::absolute(argv[2]) : rootDir;

    int k = 3, maxWorkers = 0;
    cout << "Enter kernel size (odd, 3..101): ";
    cin >> k;
    if (!cin || k < 3 || k % 2 == 0 || k > 101) { cout << "Invalid kernel size" << endl; return -1; }
    cout << "Enter max threads/processes: ";
    cin >> maxWorkers;
    if (!cin || maxWorkers < 1) { cout << "Invalid worker count" << endl; return -1; }

    const fs::path seqDir = OUT_DIR / ("output_seq_k" + to_string(k));
    const fs::path ompDir = OUT_DIR / ("output_omp_k" + to_string(k));
    const fs::path mpiDir = OUT_DIR / ("output_mpi_k" + to_string(k));

    cout << "== Sequential ==" << endl;
    run("\"" + EXE_DIR + "sequential.exe\" " + to_string(k) + commonArgs());

    cout << "== OpenMP ==" << endl;
    run("\"" + EXE_DIR + "openmp.exe\" " + to_string(k) + " " + to_string(maxWorkers) + commonArgs());
    for (int t = 1; t <= maxWorkers; t++)
        compareOutputs(seqDir, ompDir / ("t" + to_string(t)), "OpenMP " + to_string(t) + "t");

    cout << "== MPI ==" << endl;
    fs::remove(mpiDir / "summary_mpi.csv");
    for (int p = 1; p <= maxWorkers; p++) {
        run("mpiexec -n " + to_string(p) + " \"" + EXE_DIR + "mpi.exe\" " + to_string(k) + commonArgs());
        compareOutputs(seqDir, mpiDir, "MPI " + to_string(p) + "p");
    }

    const TimePair seq = readSequentialTotals(seqDir / "results.csv");
    const map<int, TimePair> omp = readSummary(ompDir / "summary_omp.csv");
    const map<int, TimePair> mpi = readSummary(mpiDir / "summary_mpi.csv");

    ofstream out(OUT_DIR / ("comparison_k" + to_string(k) + ".csv"));
    out << "workers,seq_filter_ms,omp_filter_ms,mpi_filter_ms,omp_speedup,mpi_speedup,"
        "omp_efficiency,mpi_efficiency,seq_total_ms,omp_total_ms,mpi_total_ms,"
        "omp_total_speedup,mpi_total_speedup\n";
    for (int n = 1; n <= maxWorkers; n++) {
        const TimePair o = need(omp, n, "OpenMP"), m = need(mpi, n, "MPI");
        const double so = seq.first / o.first, sm = seq.first / m.first;
        out << n << "," << seq.first << "," << o.first << "," << m.first << "," << so << "," << sm << ","
            << so / n << "," << sm / n << "," << seq.second << "," << o.second << "," << m.second << ","
            << seq.second / o.second << "," << seq.second / m.second << "\n";
    }

    const auto sSeq = readPerSize(seqDir / "results.csv");
    ofstream bySize(OUT_DIR / ("by_size_k" + to_string(k) + ".csv"));
    bySize << "workers,size,images,seq_ms,omp_ms,mpi_ms,omp_speedup,mpi_speedup\n";
    for (int n = 1; n <= maxWorkers; n++) {
        const auto sO = readPerSize(ompDir / ("results_omp_" + to_string(n) + "t.csv"));
        const auto sM = readPerSize(mpiDir / ("results_mpi_" + to_string(n) + "p.csv"));
        for (const auto& kv : sSeq) {
            if (!sO.count(kv.first) || !sM.count(kv.first)) continue;
            const double ms = kv.second.second, mo = sO.at(kv.first).second, mm = sM.at(kv.first).second;
            bySize << n << "," << kv.first.first << "x" << kv.first.second << "," << kv.second.first << ","
                << ms << "," << mo << "," << mm << "," << ms / mo << "," << ms / mm << "\n";
        }
    }
    cout << "Done. Wrote comparison_k" << k << ".csv and by_size_k" << k << ".csv" << endl;
    return 0;
}