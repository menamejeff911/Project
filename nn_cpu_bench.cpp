// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.

#include "benchmark/benchmark.h"
#include "utils.h"
#include "dense_nn.h"
#include <iostream>


static void BM_DENSENN(benchmark::State &state) {
    using namespace swiftware::hpp;

    auto *mnistData = readCSV("./data/mnist_train.csv", true);
    int total_rows = mnistData->m;
    int total_cols = mnistData->n;
    int feature_dim = total_cols - 1;

    auto *labels   = new DenseMatrix(total_rows, 1);
    auto *features = new DenseMatrix(total_rows, feature_dim);

    // TODO: Extract labels and features from mnist dataset
    for (int i = 0; i < total_rows; i++) {
        labels->data[i] = mnistData->data[i * total_cols]; // first column is label
        for (int j = 0; j < feature_dim; j++) {
            features->data[i * feature_dim + j] =
                mnistData->data[i * total_cols + (j + 1)] / 255.0f;
        }
    }

    auto *weightsOutput = readCSV("./data/model/weights_output.csv");
    auto *weightsHidden = readCSV("./data/model/weights_hidden.csv");
    auto *biasesHidden  = readCSV("./data/model/biases_hidden.csv");
    auto *biasesOutput  = readCSV("./data/model/biases_output.csv");

    ScheduleParams scheduleParams(state.range(0), state.range(1));

    for (auto _: state) {

        // Build a batch of the first 10 samples
        DenseMatrix batch(10, feature_dim);
        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < feature_dim; j++) {
                batch.data[i * feature_dim + j] =
                    features->data[i * feature_dim + j];
            }
        }

        // Run NN (GEMM!!)
        DenseMatrix *pred =
            dense_nn_gemm(&batch, weightsHidden, weightsOutput,
                          biasesHidden, biasesOutput, scheduleParams);

        state.PauseTiming();

        // Calc acc on the first 10 labels
        int correct = 0;
        for (int i = 0; i < 10; i++) {
            if ((int)pred->data[i] == (int)labels->data[i])
                correct++;
        }

        float accuracy = static_cast<float>(correct) / 10.0f;
        state.counters["Accuracy"] = accuracy;

        state.ResumeTiming();

        delete pred;
    }

    delete mnistData;
    delete labels;
    delete features;
    delete weightsOutput;
    delete weightsHidden;
    delete biasesHidden;
    delete biasesOutput;
}



static void BM_SPARSENN(benchmark::State &state) {
    auto *mnistData = swiftware::hpp::readCSV("./data/mnist_train.csv", true);
    auto *labels = new swiftware::hpp::DenseMatrix(mnistData->m, 1);
    auto *features = new swiftware::hpp::DenseMatrix(mnistData->m, mnistData->n - 1);

    //TODO: Extract labels and features from mnist dataset


    // TODO : load sparse weights and convert to CSR format

    //TODO : Implement the benchmark
    // int correctPredictions = 0;

    for (auto _: state) {
        //TODO Running the NN function

        // TODO: Calculate accuracy
        state.PauseTiming();




        state.ResumeTiming();
    }

    delete mnistData;
    delete labels;
    delete features;
}


// For baseline and simd where tile sizes are not used
BENCHMARK(BM_DENSENN)
    ->Args({16, 16})
    ->Args({32, 32})
    ->Args({64, 64})
    ->Args({128, 128})
    ->Unit(benchmark::kMicrosecond)
    ->Iterations(1)
    ->Repetitions(5);


BENCHMARK_MAIN();
