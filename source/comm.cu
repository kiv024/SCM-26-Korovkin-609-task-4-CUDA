#include <thrust/device_vector.h>
#include <thrust/reduce.h>

#define SAFE_CALL(err)do\
{if(err != 0) \
{printf("ERROR [%s] in line %d: %s\n",__FILE__,__LINE__,cudaGetErrorString(err));\
    exit(1);}}\
while(0)

__global__ void kernel_update_w_and_r(int N_x, int N_y, double* w, double* r, double alpha, double* p, double* A_applied_to_p, double* zr_next_thrust_ptr, double* D){
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if(i > 0 && i < N_x){
        int j = threadIdx.y + blockIdx.y * blockDim.y;
        if(j > 0 && j < N_y){
            int index = i * (N_y + 1) + j;
            double w_elem = w[index];
            double p_elem = p[index];
            double r_elem = r[index];
            double A_applied_to_p_elem = A_applied_to_p[index];
            double D_elem = D[index];
            w[index] = w_elem + alpha * p_elem;
            r[index] = r_elem - alpha * A_applied_to_p_elem;
            zr_next_thrust_ptr[index] = (r_elem - alpha * A_applied_to_p_elem) * (r_elem - alpha * A_applied_to_p_elem) / D_elem;
        }
    }
}

__global__ void kernel_update_p(int N_x, int N_y, double* r, double* D, double beta, double* p){
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if(i > 0 && i < N_x){
        int j = threadIdx.y + blockIdx.y * blockDim.y;
        if(j > 0 && j < N_y){
            int index = i * (N_y + 1) + j;
            double D_elem = D[index];
            double p_elem = p[index];
            double r_elem = r[index];
            p[index] = r_elem / D_elem + beta * p_elem;
        }
    }

}

__global__ void kernel_update_A_applied_to_p(int N_x, int N_y, double* p, double inv_h_x_squared, double inv_h_y_squared, double* D, double* A_applied_to_p, double* pAp_ptr, double* pp_ptr){
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if(i > 0 && i < N_x){
        int j = threadIdx.y + blockIdx.y * blockDim.y;
        if(j > 0 && j < N_y){
            int i_j = i * (N_y + 1) + j;
            int i_m1_j = (i - 1) * (N_y + 1) + j;
            int i_p1_j = (i + 1) * (N_y + 1) + j;
            int i_j_m1 = i * (N_y + 1) + j - 1;
            int i_j_p1 = i * (N_y + 1) + j + 1;
            double D_elem = D[i_j];
            double p_elem = p[i_j];
            double p_left_elem = p[i_m1_j];
            double p_right_elem = p[i_p1_j];
            double p_up_elem = p[i_j_p1];
            double p_down_elem = p[i_j_m1];
            A_applied_to_p[i_j] = (-p_left_elem - p_right_elem) * inv_h_x_squared + (-p_down_elem - p_up_elem) * inv_h_y_squared + D_elem * p_elem;
            pp_ptr[i_j] = p_elem * p_elem;
            pAp_ptr[i_j] = p_elem * ((-p_left_elem - p_right_elem) * inv_h_x_squared + (-p_down_elem - p_up_elem) * inv_h_y_squared + D_elem * p_elem);
        }
    }

}

void call_GPU(double precision, size_t &iteration_no, double* w, double* r, double* p, double* A_applied_to_p, double inv_h_x_squared, double inv_h_y_squared, double alpha_init, double zr_init, int N_x, int N_y, double* D, double pp_init, double weight){
    double alpha = alpha_init;
    double pp = pp_init;
    double error_sq = pow(alpha, 2) * pp;
    double zr_next = 0;
    double pAp = 0;
    double zr_actual = zr_init;
    double beta;
    int max_iteration_no = (N_x - 1) * (N_y - 1);

    dim3 blockDim = dim3(16, 16);
    dim3 gridDim = dim3((N_x + 1)/16 + 1, (N_y +1)/16 + 1);
    int number_of_elements = (N_x + 1) * (N_y + 1);

    double* device_w;
    double* device_r;
    double* device_p;
    double* device_A_applied_to_p;
    double* device_D;

    thrust::device_vector<double> zr_next_thrust(number_of_elements);
    double* zr_next_thrust_ptr = thrust::raw_pointer_cast(&zr_next_thrust[0]);

    thrust::device_vector<double> pAp_thrust(number_of_elements);
    double* pAp_ptr = thrust::raw_pointer_cast(&pAp_thrust[0]);

    thrust::device_vector<double> pp_thrust(number_of_elements);
    double* pp_ptr = thrust::raw_pointer_cast(&pp_thrust[0]);

    SAFE_CALL(cudaMalloc((void**) &device_w, number_of_elements * sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_r, number_of_elements * sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_p, number_of_elements * sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_A_applied_to_p, number_of_elements * sizeof(double)));
    SAFE_CALL(cudaMalloc((void**) &device_D, number_of_elements * sizeof(double)));

    SAFE_CALL(cudaMemcpy(device_w, w, number_of_elements * sizeof(double), cudaMemcpyHostToDevice));
    SAFE_CALL(cudaMemcpy(device_r, r, number_of_elements * sizeof(double), cudaMemcpyHostToDevice));
    SAFE_CALL(cudaMemcpy(device_p, p, number_of_elements * sizeof(double), cudaMemcpyHostToDevice));
    SAFE_CALL(cudaMemcpy(device_A_applied_to_p, A_applied_to_p, number_of_elements * sizeof(double), cudaMemcpyHostToDevice));
    SAFE_CALL(cudaMemcpy(device_D, D, number_of_elements * sizeof(double), cudaMemcpyHostToDevice));

    
    while(error_sq > precision * precision){
        kernel_update_w_and_r<<<gridDim, blockDim>>>(N_x, N_y, device_w, device_r, alpha, device_p, device_A_applied_to_p, zr_next_thrust_ptr, device_D);
        zr_next = thrust::reduce(zr_next_thrust.begin(), zr_next_thrust.end(), 0.0, thrust::plus<double>());

        zr_next *= weight;

        beta = zr_next / zr_actual;
        zr_actual = zr_next;

        kernel_update_p<<<gridDim, blockDim>>>(N_x, N_y, device_r, device_D, beta, device_p);
        
        kernel_update_A_applied_to_p<<<gridDim, blockDim>>>(N_x, N_y, device_p, inv_h_x_squared, inv_h_y_squared, device_D,  device_A_applied_to_p, pAp_ptr, pp_ptr);
        pAp = thrust::reduce(pAp_thrust.begin(), pAp_thrust.end(), 0.0, thrust::plus<double>());
        pp = thrust::reduce(pp_thrust.begin(), pp_thrust.end(), 0.0, thrust::plus<double>());
        pAp *= weight;
        pp *= weight;
        alpha = zr_next / pAp;

        // printf("%f %f", pAp, zr_actual);

    
        iteration_no++;
        if(iteration_no > max_iteration_no){
            break;
        }
        error_sq = pow(alpha, 2) * pp;
    }

    SAFE_CALL(cudaMemcpy(w, device_w, number_of_elements * sizeof(double), cudaMemcpyDeviceToHost));

    SAFE_CALL(cudaFree(device_w));
    SAFE_CALL(cudaFree(device_r));
    SAFE_CALL(cudaFree(device_p));
    SAFE_CALL(cudaFree(device_A_applied_to_p));
    SAFE_CALL(cudaFree(device_D));

    
}