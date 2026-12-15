#include "eqsolver.hpp"
#include <iostream>
#include <cstdio>
#include <chrono>

double phi(double x, double y){
    return sin(x + y);
}

int is_inside(double x, double y){
    if((0 < x && x < 1 && pow(y, 2) < x) || (std::abs(x-1)<1e-9 && -1 < y && y < 1)){
        return 1;
    }
    if(pow(y, 2) > x || x>1 || x < 0){
        return -1;
    }
    return 1;
}

int main(int argc, char* argv[]){
    double x_min = -0.01;
    double x_max = 1.01;
    double y_min = -1.01;
    double y_max = 1.01;
    size_t N_x;
    size_t N_y;
    size_t iteration_no = 0;
    int index;

    if (argc == 4){
        N_x = std::stoi(argv[1]);
        N_y = std::stoi(argv[2]);
        index = std::stoi(argv[3]);
    }
    else{
        N_x = 64;
        N_y = 64;
        index = 1;
    }

    auto solver = EqSolver(phi, is_inside, x_min, x_max, y_min, y_max, N_x, N_y);

    auto start = std::chrono::high_resolution_clock::now();
    auto result = solver.solve_CUDA(1e-8, iteration_no);
    auto finish = std::chrono::high_resolution_clock::now();
    auto time_taken = std::chrono::duration_cast<std::chrono::microseconds>(finish - start) / 1e6; //in seconds


    char result_filename[40];
    std::sprintf(result_filename, "./computation_result_%zu_%zu_%d.txt", N_x, N_y, index);
    FILE* file = fopen(result_filename, "w");
    std::fprintf(file, "%f %zu\n", time_taken, iteration_no);
    for(size_t i = 0; i < N_x + 1; i++){
        for(size_t j = 0; j < N_y; j++){
            std::fprintf(file, "%f ", result.get(i, j));
        }
        std::fprintf(file, "%f\n", result.get(i, N_y));
    }
    fclose(file);

}