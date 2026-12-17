#include "common.h"
#include <fstream>
#include <omp.h>

using namespace hp;
using namespace std;

int main(int argc, char** argv)
{
    Args a = parseArgs(argc, argv, true);
    validateKernelSize(a.N);
    initOpenCV();

    const int maxThreads = a.workers > 0 ? a.workers : omp_get_num_procs();
    const Kernel K = makeKernel(a.N);
    const fs::path outDir = a.out / ("output_omp_k" + to_string(a.N));
    fs::create_directories(outDir);

    const vector<fs::path> files = listImages(a.in);
    if (files.empty()) { cout << "No images in " << a.in << endl; return -1; }

    vector<double> filterTotals(maxThreads + 1, 0.0), processTotals(maxThreads + 1, 0.0);

    for (int t = 1; t <= maxThreads; t++) {
        omp_set_num_threads(t);
        const fs::path tDir = outDir / ("t" + to_string(t));
        fs::create_directories(tDir);

        ofstream csv(outDir / ("results_omp_" + to_string(t) + "t.csv"));
        csv << "image,width,height,time_ms\n";
        cout << "=============================\n"
            << "OPENMP PROCESSING (" << t << " threads, kernel " << a.N << "x" << a.N << ")\n"
            << "=============================" << endl;

        double totalFilter = 0;
        const auto start = Clock::now();

        for (const auto& file : files) {
            cv::Mat image;
            vector<cv::Mat> channels;
            if (!loadYCrCb(file, image, channels)) {
                cout << "Could not load, skipping: " << file.string() << endl;
                continue;
            }
            const int rows = image.rows, cols = image.cols;
            cv::Mat highPass(rows, cols, CV_8UC1), sharpY(rows, cols, CV_8UC1);
            const uint8_t* src = channels[0].data;
            uint8_t* hpOut = highPass.data;
            uint8_t* shOut = sharpY.data;

            const auto t0 = Clock::now();
#pragma omp parallel
            {
                const int id = omp_get_thread_num(), n = omp_get_num_threads();
                const int y0 = (int)((long long)rows * id / n);
                const int y1 = (int)((long long)rows * (id + 1) / n);
                highpassRows(src, 0, rows, cols, K, y0, y1, hpOut + (size_t)y0 * cols, shOut + (size_t)y0 * cols);
            }
            const double ms = msSince(t0);
            totalFilter += ms;

            saveOutputs(tDir, file.stem().string(), channels, highPass, sharpY);

            cout << file.filename().string() << "  " << cols << "x" << rows << "  (" << ms << " ms)\n";
            csv << file.filename().string() << "," << cols << "," << rows << "," << ms << "\n";
        }

        const double entire = msSince(start);
        csv << "TOTAL_FILTER_ONLY,,," << totalFilter << "\n";
        csv << "TOTAL_ENTIRE_PROCESS,,," << entire << "\n";
        filterTotals[t] = totalFilter;
        processTotals[t] = entire;
        cout << "Total filter time: " << totalFilter << " ms.  Entire process: " << entire << " ms." << endl;
    }

    ofstream summary(outDir / "summary_omp.csv");
    summary << "threads,filter_only_ms,entire_process_ms,speedup,efficiency\n";
    cout << "=============================\nSUMMARY (speedup vs 1 OpenMP thread, filter-only)\n"
        << "=============================" << endl;
    for (int t = 1; t <= maxThreads; t++) {
        const double sp = filterTotals[1] / filterTotals[t];
        summary << t << "," << filterTotals[t] << "," << processTotals[t] << "," << sp << "," << sp / t << "\n";
        cout << t << " threads: " << filterTotals[t] << " ms  speedup " << sp
            << "x  efficiency " << 100 * sp / t << "%\n";
    }
    return 0;
}