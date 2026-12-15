OMP :
	xlC_r -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -qsmp=omp -I ./include -std=c++11 ./main.cpp ./source/eqsolver.cpp -o EqSolver

SEQ :
	xlC_r -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -I ./include -std=c++11 ./main.cpp ./source/eqsolver.cpp -o EqSolver_seq

MPI :
	mpixlC -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -I ./include -std=c++11 ./main.cpp ./source/eqsolver.cpp -o EqSolver_MPI

HYB :
	mpixlC -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -qsmp=omp -I ./include -std=c++11 ./main.cpp ./source/eqsolver.cpp -o EqSolver_HYB

CUDA :
	nvcc -std=c++11 -I ./include ./source/eqsolver.cpp ./main.cpp -c
	nvcc -arch=sm_60 -Xptxas -v ./source/comm.cu -c
	nvcc comm.o main.o eqsolver.o -o EqSolver_CUDA
	rm comm.o main.o eqsolver.o