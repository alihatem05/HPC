#include "common.h"
#include <fstream>
#include <mpi.h>

using namespace hp;
using namespace std;

int main(int argc, char** argv)
{
    Args a = parseArgs(argc, argv, false);
    validateKernelSize(a.N);

    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    initOpenCV();

    const Kernel K = makeKernel(a.N);
    const int half = K.half;
    const fs::path outDir = a.out / ("output_mpi_k" + to_string(a.N));

    vector<fs::path> files;
    int numFiles = 0;
    if (rank == 0) {
        fs::create_directories(outDir);
        files = listImages(a.in);
        numFiles = (int)files.size();
        if (numFiles == 0) cout << "No images in " << a.in << endl;
    }
    MPI_Bcast(&numFiles, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (numFiles == 0) { MPI_Finalize(); return -1; }

    ofstream csv;
    if (rank == 0) {
        csv.open(outDir / ("results_mpi_" + to_string(size) + "p.csv"));
        csv << "image,width,height,time_ms\n";
        cout << "=============================\n"
            << "MPI PROCESSING (" << size << " processes, kernel " << a.N << "x" << a.N << ")\n"
            << "=============================" << endl;
    }

    double totalFilter = 0;
    const double start = MPI_Wtime();

    for (int i = 0; i < numFiles; i++) {
        cv::Mat image, highPass, sharpY;
        vector<cv::Mat> channels;
        int dims[2] = { 0, 0 };

        if (rank == 0) {
            if (!loadYCrCb(files[i], image, channels))
                cout << "Could not load, skipping: " << files[i].string() << endl;
            else {
                dims[0] = image.rows;
                dims[1] = image.cols;
                highPass.create(image.rows, image.cols, CV_8UC1);
                sharpY.create(image.rows, image.cols, CV_8UC1);
            }
        }
        MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
        if (dims[0] == 0) continue;

        const int rows = dims[0], cols = dims[1];
        const int base = rows / size, rem = rows % size;

        vector<int> sendCounts(size), sendDispls(size), recvCounts(size), recvDispls(size);
        int myLo = 0, myStart = 0, myRows = 0;
        for (int r = 0; r < size; r++) {
            const int lr = base + (r < rem ? 1 : 0);
            const int st = r * base + min(r, rem);
            int lo = st, hi = st;
            if (lr > 0) {
                lo = max(0, st - half);
                hi = min(rows, st + lr + half);
            }
            sendCounts[r] = (hi - lo) * cols;
            sendDispls[r] = lo * cols;
            recvCounts[r] = lr * cols;
            recvDispls[r] = st * cols;
            if (r == rank) { myLo = lo; myStart = st; myRows = lr; }
        }

        vector<uint8_t> localIn((size_t)sendCounts[rank]);
        vector<uint8_t> localHp((size_t)myRows * cols), localSharp((size_t)myRows * cols);

        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();

        if (size == 1) {
            highpassRows(channels[0].data, 0, rows, cols, K, 0, rows, highPass.data, sharpY.data);
        }
        else {
            MPI_Scatterv(rank == 0 ? channels[0].data : nullptr, sendCounts.data(), sendDispls.data(),
                MPI_UNSIGNED_CHAR, localIn.data(), sendCounts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

            if (myRows > 0)
                highpassRows(localIn.data(), myLo, rows, cols, K, myStart, myStart + myRows,
                    localHp.data(), localSharp.data());

            MPI_Gatherv(localHp.data(), myRows * cols, MPI_UNSIGNED_CHAR,
                rank == 0 ? highPass.data : nullptr, recvCounts.data(), recvDispls.data(),
                MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
            MPI_Gatherv(localSharp.data(), myRows * cols, MPI_UNSIGNED_CHAR,
                rank == 0 ? sharpY.data : nullptr, recvCounts.data(), recvDispls.data(),
                MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        }

        const double localMs = (MPI_Wtime() - t0) * 1000.0;
        double ms = 0.0;
        MPI_Reduce(&localMs, &ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            totalFilter += ms;
            saveOutputs(outDir, files[i].stem().string(), channels, highPass, sharpY);
            cout << files[i].filename().string() << "  " << cols << "x" << rows << "  (" << ms << " ms)\n";
            csv << files[i].filename().string() << "," << cols << "," << rows << "," << ms << "\n";
        }
    }

    const double entire = (MPI_Wtime() - start) * 1000.0;

    if (rank == 0) {
        csv << "TOTAL_FILTER_ONLY,,," << totalFilter << "\n";
        csv << "TOTAL_ENTIRE_PROCESS,,," << entire << "\n";

        const fs::path summaryPath = outDir / "summary_mpi.csv";
        const bool exists = fs::exists(summaryPath);
        ofstream summary(summaryPath, ios::app);
        if (!exists) summary << "processes,filter_only_ms,entire_process_ms\n";
        summary << size << "," << totalFilter << "," << entire << "\n";

        cout << "Total filter time: " << totalFilter << " ms.  Entire process: " << entire << " ms." << endl;
    }
    MPI_Finalize();
    return 0;
}