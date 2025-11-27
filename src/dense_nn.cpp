// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.

#include "dense_nn.h"
#include <cmath>
#include <algorithm>
#include <chrono>


namespace swiftware::hpp {


    // TODO Implement Dense NN with GEMM
    DenseMatrix *dense_nn_gemm(DenseMatrix *InData,
                               DenseMatrix *W1, DenseMatrix *W2, DenseMatrix *B1, DenseMatrix *B2, ScheduleParams Sp) {
        int batch = InData->m;
        int input_dim = InData->n;
        int hidden_dim = W1->m;
        int output_dim = W2->m;

        // Output prediction vector
        DenseMatrix *pred = new DenseMatrix(batch, 1);

        // Allocate H (batch x hidden)
        DenseMatrix H(batch, hidden_dim);

        // Allocate Z (batch x output)
        DenseMatrix Z(batch, output_dim);

        // 1: compute W1_T (n x h)
        DenseMatrix W1_T(input_dim, hidden_dim);
        for (int i = 0; i < hidden_dim; ++i)
            for (int j = 0; j < input_dim; ++j)
                W1_T.data[j * hidden_dim + i] = W1->data[i * input_dim + j];

        // 2: H = InData * W1_T
        gemm(batch, hidden_dim, input_dim,
             InData->data.data(),
             W1_T.data.data(),
             H.data.data(),
             Sp);

        // 3: add B1 and apply tanh
        for (int i = 0; i < batch; ++i)
            for (int j = 0; j < hidden_dim; ++j)
                H.data[i * hidden_dim + j] =
                    std::tanh(H.data[i * hidden_dim + j] + B1->data[j]);

        // 4: compute W2_T (h x m)
        DenseMatrix W2_T(hidden_dim, output_dim);
        for (int i = 0; i < output_dim; ++i)
            for (int j = 0; j < hidden_dim; ++j)
                W2_T.data[j * output_dim + i] = W2->data[i * hidden_dim + j];

        // 5: Z = H * W2_T
        gemm(batch, output_dim, hidden_dim,
             H.data.data(),
             W2_T.data.data(),
             Z.data.data(),
             Sp);

        // 6: add B2 and apply sigmoid
        auto sigmoid = [](float x) {
            return 1.0f / (1.0f + std::exp(-x));
        };

        for (int i = 0; i < batch; ++i)
            for (int j = 0; j < output_dim; ++j)
                Z.data[i * output_dim + j] =
                    sigmoid(Z.data[i * output_dim + j] + B2->data[j]);

        // 7: argmax per row
        for (int i = 0; i < batch; ++i) {
            int best = 0;
            float best_val = Z.data[i * output_dim + 0];

            for (int j = 1; j < output_dim; ++j) {
                float v = Z.data[i * output_dim + j];
                if (v > best_val) {
                    best_val = v;
                    best = j;
                }
            }
            pred->data[i] = best;
        }

        return pred;
    }

    //TODO: Implement Dense NN with GEMV
    DenseMatrix *dense_nn_gemv(DenseMatrix *InData, DenseMatrix *W1, DenseMatrix *W2, DenseMatrix *B1, DenseMatrix *B2, ScheduleParams Sp){
        int batch = InData->m;
        int input_dim = InData->n;
        int hidden_dim = W1->m;
        int output_dim = W2->m;

        DenseMatrix *pred = new DenseMatrix(batch, 1);

        // temp vectors
        std::vector<float> h(hidden_dim);
        std::vector<float> z(output_dim);

        auto sigmoid = [](float x) {
            return 1.0f / (1.0f + std::exp(-x));
        };

        for (int b = 0; b < batch; ++b) {

            // 1: h = W1 * x
            gemv(hidden_dim, input_dim,
                 W1->data.data(),
                 &InData->data[b * input_dim],
                 h.data(),
                 Sp);

            // add B1 + tanh
            for (int j = 0; j < hidden_dim; ++j)
                h[j] = std::tanh(h[j] + B1->data[j]);

            // 2: z = W2 * h
            gemv(output_dim, hidden_dim,
                 W2->data.data(),
                 h.data(),
                 z.data(),
                 Sp);

            // add B2 + sigmoid
            for (int j = 0; j < output_dim; ++j)
                z[j] = sigmoid(z[j] + B2->data[j]);

            // 3: argmax
            int best = 0;
            float best_val = z[0];
            for (int j = 1; j < output_dim; ++j) {
                if (z[j] > best_val) {
                    best = j;
                    best_val = z[j];
                }
            }
            pred->data[b] = best;
        }

        return pred;
    }

#ifdef USE_MKL
    void gemmMKL(int m, int n, int k, const float *A, const float *B, float *C, ScheduleParams Sp);
    void gemvMKL(int m, int n, const float *A, const float *x, float *y, ScheduleParams Sp);
    
    DenseMatrix *dense_nn_mkl_gemm(DenseMatrix *InData,
                              DenseMatrix *W1, DenseMatrix *W2, DenseMatrix *B1, DenseMatrix *B2, ScheduleParams Sp) {
        int batchSize = InData->m;
        DenseMatrix *pred = new DenseMatrix(batchSize, 1);


        return pred;
    }
    
    DenseMatrix *dense_nn_mkl_gemv(DenseMatrix *InData,
                                   DenseMatrix *W1, DenseMatrix *W2, DenseMatrix *B1, DenseMatrix *B2, ScheduleParams Sp) {
        int batchSize = InData->m;
        DenseMatrix *pred = new DenseMatrix(batchSize, 1);


        return pred;
    }
#endif

}