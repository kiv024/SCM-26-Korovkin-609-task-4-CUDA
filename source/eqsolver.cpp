#include "eqsolver.hpp"

EqSolver::EqSolver(double (*phi)(double, double), int (*is_inside)(double, double), double x_min, double x_max, double y_min, double y_max, size_t N_x, size_t N_y) :
x_min(x_min), x_max(x_max), y_min(y_min), y_max(y_max), N_x(N_x), N_y(N_y), phi(phi), is_inside(is_inside)
{
    this->h_x = (x_max - x_min) / N_x;
    this->h_y = (y_max - y_min) / N_y;
    init_matricies();
    // init_no_of_divisions();

    // const char* error_name = "./error_data.txt";
    // this->error_data = fopen(error_name, "w");

    // const char* two_hundred_step_name = "./diff_data.txt";
    // this->each_200th_step = fopen(two_hundred_step_name, "w");
}

EqSolver::~EqSolver()
{
    // fclose(this->error_data);
    // fclose(this->each_200th_step);
}

void EqSolver::init_matricies()
{
    this->S = Matrix<double>(N_x+1, N_y+1);
    this->Q = Matrix<double>(N_x+1, N_y+1);
    this->B = Matrix<double>(N_x+1, N_y+1);
    this->D = Matrix<double>(N_x+1, N_y+1);

    double area = this->h_x*this->h_y;
    #pragma omp parallel for shared(S, area)
    for (size_t i = 1; i <= this->N_x - 1; i++){
        for (size_t j = 1; j <= this->N_y - 1; j++){
            int sum = 0;

            double x_left = x_min + i * h_x - 0.5 * h_x;
            double x_right = x_min + i * h_x + 0.5 * h_x;
            double y_down = y_min + j * h_y - 0.5 * h_y;
            double y_up = y_min + j * h_y + 0.5 * h_y;

            auto in_ld = this->is_inside(x_left, y_down);
            auto in_lu = this->is_inside(x_left, y_up);
            auto in_ru = this->is_inside(x_right, y_up);
            auto in_rd = this->is_inside(x_right, y_down);

            sum += 1.0 + in_ld;
            sum += 1.0 + in_rd;
            sum += 1.0 + in_lu;
            sum += 1.0 + in_ru;

            this->S.set(i, j, (area/8.0)*sum);
        }
    }

    
    #pragma omp parallel for
    for(size_t i = 1; i <= N_x-1; i++){
        for(size_t j = 1; j <= N_y-1; j++){
            Q.set(i, j, (h_x * h_y - S.get(i, j)) / (h_x * h_y * pow(std::max(h_x, h_y), 4)));
            B.set(i, j, 1 + Q.get(i, j) * phi(x_min + i * h_x, y_min + j * h_y));
            D.set(i, j, 2.0 / pow(h_x, 2) + 2.0 / pow(h_y, 2) + Q.get(i, j));
        }
    }
}

double EqSolver::sc_prod(Matrix<double> first, Matrix<double> second)
{
    double result = 0.0;
    #pragma omp parallel for reduction(+ : result)
    for(size_t i = 1; i <= N_x-1; i++){
        for(size_t j = 1; j <= N_y-1; j++){
            result += h_x * h_y * first.get(i, j) * second.get(i, j);
        }
    }   
    return result;
}

Matrix<double> EqSolver::hadamard_inverse(Matrix<double> multiplicand, Matrix<double> product)
{
    Matrix<double> result(N_x+1, N_y+1);
    #pragma omp parallel for
    for(size_t i = 1; i <= N_x-1; i++){
        for(size_t j = 1; j <=N_y-1; j++){
            result.set(i, j, product.get(i, j) / multiplicand.get(i, j));
        }
    }   
    return result;

}

Matrix<double> EqSolver::A(Matrix<double> w)
{
    Matrix<double> result(N_x+1, N_y+1);
    #pragma omp parallel for
    for(size_t i = 1; i <= N_x-1; i++){
        for(size_t j = 1; j <= N_y-1; j++){
            result.set(i, j, (-w.get(i-1, j) + 2 * w.get(i, j) - w.get(i+1, j)) / pow(h_x, 2) + (-w.get(i, j-1) + 2 * w.get(i, j) - w.get(i, j+1)) / pow(h_y, 2) + Q.get(i, j) * w.get(i, j));
        }
    }   
    return result;
}

// void EqSolver::init_no_of_divisions()
// {
//     no_of_divisions_x = 1;
//     no_of_divisions_y = 1;
//     int no_of_processes;
//     // MPI_Comm_size(MPI_COMM_WORLD, &no_of_processes);

//     if(no_of_processes == 2){
//         no_of_divisions_x = 2;
//         // no_of_divisions_y = 1;
//     }
//     if(no_of_processes == 4){
//         no_of_divisions_x = 2;
//         no_of_divisions_y = 2;
//     }
//     if(no_of_processes == 8){
//         no_of_divisions_x = 4;
//         no_of_divisions_y = 2;
//     }
//     if(no_of_processes == 16){
//         no_of_divisions_x = 4;
//         no_of_divisions_y = 4;
//     }
//     if(no_of_processes == 32){
//         no_of_divisions_x = 8;
//         no_of_divisions_y = 4;
//     }
// }

inline int EqSolver::get_x_range_min(int x_proc_coord)
{
    return std::floor(((double) (N_x - 1)) / no_of_divisions_x * x_proc_coord) + 1;
}

inline int EqSolver::get_x_range_max(int x_proc_coord)
{
    return get_x_range_min(x_proc_coord + 1) - 1;
}

inline int EqSolver::get_y_range_min(int y_proc_coord)
{
    return std::floor(((double) (N_y - 1)) / no_of_divisions_y * y_proc_coord) + 1;
}

inline int EqSolver::get_y_range_max(int y_proc_coord)
{
    return get_y_range_min(y_proc_coord + 1) - 1;
}

Matrix<double> EqSolver::gradient_solve(double precision, size_t &iteration_no)
{
    Matrix<double> result(N_x+1, N_y+1);
    Matrix<double> r_actual(N_x+1, N_y+1);
    Matrix<double> r_next(N_x+1, N_y+1);
    Matrix<double> w_actual(N_x+1, N_y+1);
    Matrix<double> w_next(N_x+1, N_y+1);
    Matrix<double> z_actual(N_x+1, N_y+1);
    Matrix<double> z_next(N_x+1, N_y+1);
    Matrix<double> p_actual(N_x+1, N_y+1);
    Matrix<double> p_next(N_x+1, N_y+1);
    double alpha;
    double beta;

    r_actual = B - A(w_actual);
    z_actual = hadamard_inverse(D, r_actual);
    p_actual = z_actual;
    alpha = sc_prod(z_actual, r_actual) / sc_prod(A(p_actual), p_actual);
    w_next = w_actual + alpha * p_actual;
    while(sc_prod(w_actual - w_next, w_actual - w_next) > 1e-16){
        w_actual = w_next;
        r_next = r_actual - alpha * A(p_actual);
        z_next = hadamard_inverse(D, r_next);
        beta = sc_prod(z_next, r_next) / sc_prod(z_actual, r_actual);
        p_next = z_next + beta * p_actual;
        alpha = sc_prod(z_next, r_next) / sc_prod(A(p_next), p_next);
        w_next = w_actual + alpha * p_next;

        p_actual = p_next;
        r_actual = r_next;
        z_actual = z_next;
    
        iteration_no++;
    }
    return w_next;
}

Matrix<double> EqSolver::solve_straightforward(double precision, size_t &iteration_no)
{
    Matrix<double> r(N_x+1, N_y+1);
    Matrix<double> w(N_x+1, N_y+1);
    Matrix<double> p(N_x+1, N_y+1);
    Matrix<double> A_applied_to_p(N_x+1, N_y+1);
    double alpha;
    double beta;

    double zr_next;
    double error_sq;
    
    double pAp;
    double pp;
    double weight = h_x * h_y;

    size_t max_iteration_no = (N_x - 1) * (N_y - 1);

    r = B - A(w);
    p = hadamard_inverse(D, r);
    pp = sc_prod(p, p);
    double zr_actual = sc_prod(p, r);
    A_applied_to_p = A(p);
    alpha = zr_actual / sc_prod(A_applied_to_p, p);
    double inv_h_x_squared = 1.0 / pow(h_x, 2);
    double inv_h_y_squared = 1.0 / pow(h_y, 2);
    error_sq = pow(alpha, 2) * pp;
    while(error_sq > precision * precision){
        zr_next = 0;
        #pragma omp parallel for reduction(+ : zr_next)
        for(size_t i = 1; i <= N_x-1; i++){
            for(size_t j = 1; j <=N_y-1; j++){
                w.set(i, j, w.get(i, j) + alpha * p.get(i, j));
                r.set(i, j, r.get(i, j) - alpha * A_applied_to_p.get(i, j));
                zr_next += r.get(i, j) / D.get(i, j) * r.get(i, j); 
            }
        }
        zr_next *= weight;

        beta = zr_next / zr_actual;
        zr_actual = zr_next;

        pAp = 0;
        pp = 0;

        #pragma omp parallel for
        for(size_t i = 1; i <= N_x-1; i++){
            for(size_t j = 1; j <= N_y-1; j++){
                p.set(i, j, r.get(i, j) / D.get(i, j) + beta * p.get(i, j));
            }
        }

        #pragma omp parallel for reduction(+ : pAp, pp)
        for(size_t i = 1; i <= N_x-1; i++){
            for(size_t j = 1; j <= N_y-1; j++){
                A_applied_to_p.set(i, j, (-p.get(i-1, j) - p.get(i+1, j)) * inv_h_x_squared + (-p.get(i, j-1) - p.get(i, j+1)) * inv_h_y_squared + D.get(i, j) * p.get(i, j));
                pAp += A_applied_to_p.get(i, j) * p.get(i, j); 
                pp += p.get(i, j) * p.get(i, j);
            }
        }
        pAp *= weight;
        pp *= weight;
        alpha = zr_next / pAp;

    
        iteration_no++;
        if(iteration_no > max_iteration_no){
            break;
        }
        error_sq = pow(alpha, 2) * pp;
    }
    // std::fprintf(this->error_data, "%.10f\n", sqrt(error_sq));
    // for(size_t i = 0; i < N_x + 1; i++){
    //     for(size_t j = 0; j < N_y+1; j++){
    //         std::fprintf(this->each_200th_step, "%.10f ", alpha * p.get(i, j));
    //     }
    //     std::fprintf(this->each_200th_step, "\n");
    // }
    // std::fprintf(this->each_200th_step, "\n");
    
    return w;
}

Matrix<double> EqSolver::solve_CUDA(double precision, size_t &iteration_no)
{
    Matrix<double> r(N_x+1, N_y+1);
    Matrix<double> w(N_x+1, N_y+1);
    Matrix<double> p(N_x+1, N_y+1);
    Matrix<double> A_applied_to_p(N_x+1, N_y+1);
    double alpha;
    double pp;
    double weight = h_x * h_y;

    r = B - A(w);
    p = hadamard_inverse(D, r);
    pp = sc_prod(p, p);
    double zr_actual = sc_prod(p, r);
    A_applied_to_p = A(p);
    alpha = zr_actual / sc_prod(A_applied_to_p, p);
    double inv_h_x_squared = 1.0 / pow(h_x, 2);
    double inv_h_y_squared = 1.0 / pow(h_y, 2);

    call_GPU(precision, iteration_no, w.get_ptr(0, 0), r.get_ptr(0, 0), p.get_ptr(0, 0), A_applied_to_p.get_ptr(0, 0), inv_h_x_squared, inv_h_y_squared, alpha, zr_actual, N_x, N_y, D.get_ptr(0, 0), pp, weight);

    return w;
}

// Matrix<double> EqSolver::solve_straightforward_MPI(double precision, size_t &iteration_no)
// {
//     MPI_Comm grid;
//     int dims[2] = {no_of_divisions_x, no_of_divisions_y};
//     int periods[2] = {0, 0};
//     int coords[2];
//     int neighbours_ranks[4];
//     int x_range_min;
//     int x_range_max;
//     int y_range_min;
//     int y_range_max;
//     int loc_x_dim;
//     int loc_y_dim;
//     MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    
//     int rank;
//     MPI_Comm_rank(grid, &rank);

//     MPI_Cart_coords(grid, rank, 2, coords);

//     MPI_Cart_shift(grid, 1, 1, &neighbours_ranks[1], &neighbours_ranks[0]);
//     MPI_Cart_shift(grid, 0, 1, &neighbours_ranks[2], &neighbours_ranks[3]);

//     x_range_min = get_x_range_min(coords[0]);
//     x_range_max = get_x_range_max(coords[0]);
//     y_range_min = get_y_range_min(coords[1]);
//     y_range_max = get_y_range_max(coords[1]);
//     loc_x_dim = x_range_max - x_range_min + 1;
//     loc_y_dim = y_range_max - y_range_min + 1;

//     Matrix<double> loc_r(loc_x_dim, loc_y_dim);
//     Matrix<double> loc_w(loc_x_dim, loc_y_dim);
//     Matrix<double> loc_p(loc_x_dim, loc_y_dim);
//     Matrix<double> loc_A_applied_to_p(loc_x_dim, loc_y_dim);
//     double alpha;
//     double beta;

//     double loc_zr_actual = 0;
//     double loc_zr_next = 0;
//     double loc_error_sq = 0;
    
//     double loc_pAp = 0;
//     double loc_pp = 0;
//     double weight = h_x * h_y;
//     double inv_h_x_squared = 1.0 / pow(h_x, 2);
//     double inv_h_y_squared = 1.0 / pow(h_y, 2);

//     int max_iteration_no = (N_x - 1) * (N_y - 1);

//     // r = B - A(w);
//     // p = hadamard_inverse(D, r);
//     // pp = sc_prod(p, p);
//     // zr_actual = sc_prod(p, r);
//     for(int i = 0; i < loc_x_dim; i++){
//         for (int j = 0; j < loc_y_dim; j++){
//             loc_r.set(i, j, B.get(x_range_min + i, y_range_min + j));
//             loc_p.set(i, j, loc_r.get(i, j) / D.get(x_range_min + i, y_range_min + j));
//             loc_pp += loc_p.get(i, j) * loc_p.get(i, j);
//             loc_zr_actual += loc_p.get(i, j) * loc_r.get(i, j);
//         }
//     }
//     loc_pp *= weight;
//     loc_zr_actual *= weight;
    
//     int buf_len = std::max(get_x_range_max(0)+1, get_y_range_max(0)+1);
//     Matrix<double> send_p(4, buf_len);
//     Matrix<double> recv_p(4, buf_len);
//     for(int i = 0; i < loc_x_dim; i++){
//         send_p.set(0, i, loc_p.get(i, loc_y_dim - 1));
//         send_p.set(1, i, loc_p.get(i, 0));
//     }
//     for(int j = 0; j < loc_y_dim; j++){
//         send_p.set(2, j, loc_p.get(0, j));
//         send_p.set(3, j, loc_p.get(loc_x_dim - 1, j));
//     }

//     MPI_Request send_p_requests[4] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};
//     MPI_Request recv_p_requests[4] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};

//     // A_applied_to_p = A(p);
//     for(int k = 0; k <= 3; k++){
//         MPI_Isend(send_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &send_p_requests[k]);
//         MPI_Irecv(recv_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &recv_p_requests[k]);
//     }

//     for(int i = 1; i < loc_x_dim - 1; i++){
//         for(int j = 1; j < loc_y_dim - 1; j++){
//             loc_A_applied_to_p.set(i, j, (-loc_p.get(i-1, j) - loc_p.get(i+1, j)) * inv_h_x_squared + (-loc_p.get(i, j-1) - loc_p.get(i, j+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + j) * loc_p.get(i, j));
//             loc_pAp += loc_A_applied_to_p.get(i, j) * loc_p.get(i, j);
//         }
//     }
//     MPI_Waitall(4, send_p_requests, MPI_STATUSES_IGNORE);
//     MPI_Waitall(4, recv_p_requests, MPI_STATUSES_IGNORE);

    
//     for(int i = 1; i < loc_x_dim - 1; i++){
//         loc_A_applied_to_p.set(i, loc_y_dim - 1, (-loc_p.get(i-1, loc_y_dim - 1) - loc_p.get(i+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(i, loc_y_dim - 1-1) - recv_p.get(0, i)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1));
//         loc_pAp += loc_A_applied_to_p.get(i, loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1);
//         loc_A_applied_to_p.set(i, 0, (-loc_p.get(i-1, 0) - loc_p.get(i+1, 0)) * inv_h_x_squared + (-recv_p.get(1, i) - loc_p.get(i, 0+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + 0) * loc_p.get(i, 0));
//         loc_pAp += loc_A_applied_to_p.get(i, 0) * loc_p.get(i, 0);
//     }
//     for(int j = 1; j < loc_y_dim - 1; j++){
//         loc_A_applied_to_p.set(0, j, (-recv_p.get(2, j) - loc_p.get(0+1, j)) * inv_h_x_squared + (-loc_p.get(0, j-1) - loc_p.get(0, j+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + j) * loc_p.get(0, j));
//         loc_pAp += loc_A_applied_to_p.get(0, j) * loc_p.get(0, j);
//         loc_A_applied_to_p.set(loc_x_dim - 1, j, (-loc_p.get(loc_x_dim - 1-1, j) - recv_p.get(3, j)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, j-1) - loc_p.get(loc_x_dim - 1, j+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + j) * loc_p.get(loc_x_dim - 1, j));
//         loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, j) * loc_p.get(loc_x_dim - 1, j);
//     }
//     loc_A_applied_to_p.set(0, 0, (-recv_p.get(2, 0) - loc_p.get(0+1, 0)) * inv_h_x_squared + (-recv_p.get(1, 0) - loc_p.get(0, 0+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + 0) * loc_p.get(0, 0));
//     loc_pAp += loc_A_applied_to_p.get(0, 0) * loc_p.get(0, 0);
//     loc_A_applied_to_p.set(0, loc_y_dim - 1, (-recv_p.get(2, loc_y_dim - 1) - loc_p.get(0+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(0, loc_y_dim - 1-1) - recv_p.get(0, 0)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1));
//     loc_pAp += loc_A_applied_to_p.get(0, loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1);
//     loc_A_applied_to_p.set(loc_x_dim - 1, 0, (-loc_p.get(loc_x_dim - 1-1, 0) - recv_p.get(3, 0)) * inv_h_x_squared + (-recv_p.get(1, loc_x_dim - 1) - loc_p.get(loc_x_dim - 1, 0+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + 0) * loc_p.get(loc_x_dim -1, 0));
//     loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, 0) * loc_p.get(loc_x_dim - 1, 0);
//     loc_A_applied_to_p.set(loc_x_dim - 1, loc_y_dim - 1, (-loc_p.get(loc_x_dim - 1-1, loc_y_dim - 1) - recv_p.get(3, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, loc_y_dim - 1-1) - recv_p.get(0, loc_x_dim - 1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1));
//     loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1);

//     loc_pAp *= weight;
    
//     double global_zr_actual = 0;
//     double global_pAp = 0;
//     MPI_Barrier(grid);
//     MPI_Allreduce(&loc_zr_actual, &global_zr_actual, 1, MPI_DOUBLE, MPI_SUM, grid);
//     MPI_Allreduce(&loc_pAp, &global_pAp, 1, MPI_DOUBLE, MPI_SUM, grid);
    
//     alpha = global_zr_actual / global_pAp;
    
//     loc_error_sq = pow(alpha, 2) * loc_pp;
//     double global_error_sq = 0;
//     MPI_Barrier(grid);
//     MPI_Allreduce(&loc_error_sq, &global_error_sq, 1, MPI_DOUBLE, MPI_SUM, grid);

//     double global_zr_next = 0;
//     int loc_iteration_no = 1;
//     while(global_error_sq > precision * precision){
//         if(rank == 0){
//             std::fprintf(this->error_data, "%.10f\n", sqrt(global_error_sq));
//         }
//         loc_zr_next = 0;
//         for(int i = 0; i < loc_x_dim; i++){
//             for(int j = 0; j < loc_y_dim; j++){
//                 loc_w.set(i, j, loc_w.get(i, j) + alpha * loc_p.get(i, j));
//                 loc_r.set(i, j, loc_r.get(i, j) - alpha * loc_A_applied_to_p.get(i, j));
//                 loc_zr_next += loc_r.get(i, j) / D.get(x_range_min + i, y_range_min + j) * loc_r.get(i, j); 
//             }
//         }
//         loc_zr_next *= weight;
//         MPI_Barrier(grid);
//         MPI_Allreduce(&loc_zr_next, &global_zr_next, 1, MPI_DOUBLE, MPI_SUM, grid);


//         beta = global_zr_next / global_zr_actual;
//         global_zr_actual = global_zr_next;

//         loc_pAp = 0;
//         loc_pp = 0;


//         for(int i = 0; i < loc_x_dim; i++){
//             for(int j = 0; j < loc_y_dim; j++){
//                 loc_p.set(i, j, loc_r.get(i, j) / D.get(x_range_min + i, y_range_min + j) + beta * loc_p.get(i, j));
//                 loc_pp += loc_p.get(i, j) * loc_p.get(i, j);
//             }
//         }
//         loc_pp *= weight;

//         for(int i = 0; i < loc_x_dim; i++){
//             send_p.set(0, i, loc_p.get(i, loc_y_dim - 1));
//             send_p.set(1, i, loc_p.get(i, 0));
//         }
//         for(int j = 0; j < loc_y_dim; j++){
//             send_p.set(2, j, loc_p.get(0, j));
//             send_p.set(3, j, loc_p.get(loc_x_dim - 1, j));
//         }

//         for(int k = 0; k <= 3; k++){
//             MPI_Isend(send_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &send_p_requests[k]);
//             MPI_Irecv(recv_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &recv_p_requests[k]);
//         }

//         for(int i = 1; i < loc_x_dim - 1; i++){
//             for(int j = 1; j < loc_y_dim - 1; j++){
//                 loc_A_applied_to_p.set(i, j, (-loc_p.get(i-1, j) - loc_p.get(i+1, j)) * inv_h_x_squared + (-loc_p.get(i, j-1) - loc_p.get(i, j+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + j) * loc_p.get(i, j));
//                 loc_pAp += loc_A_applied_to_p.get(i, j) * loc_p.get(i, j);
//             }
//         }
//         MPI_Waitall(4, send_p_requests, MPI_STATUSES_IGNORE);
//         MPI_Waitall(4, recv_p_requests, MPI_STATUSES_IGNORE);
        
//         for(int i = 1; i < loc_x_dim - 1; i++){
//             loc_A_applied_to_p.set(i, loc_y_dim - 1, (-loc_p.get(i-1, loc_y_dim - 1) - loc_p.get(i+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(i, loc_y_dim - 1-1) - recv_p.get(0, i)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1));
//             loc_pAp += loc_A_applied_to_p.get(i, loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1);
//             loc_A_applied_to_p.set(i, 0, (-loc_p.get(i-1, 0) - loc_p.get(i+1, 0)) * inv_h_x_squared + (-recv_p.get(1, i) - loc_p.get(i, 0+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + 0) * loc_p.get(i, 0));
//             loc_pAp += loc_A_applied_to_p.get(i, 0) * loc_p.get(i, 0);
//         }
//         for(int j = 1; j < loc_y_dim - 1; j++){
//             loc_A_applied_to_p.set(0, j, (-recv_p.get(2, j) - loc_p.get(0+1, j)) * inv_h_x_squared + (-loc_p.get(0, j-1) - loc_p.get(0, j+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + j) * loc_p.get(0, j));
//             loc_pAp += loc_A_applied_to_p.get(0, j) * loc_p.get(0, j);
//             loc_A_applied_to_p.set(loc_x_dim - 1, j, (-loc_p.get(loc_x_dim - 1-1, j) - recv_p.get(3, j)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, j-1) - loc_p.get(loc_x_dim - 1, j+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + j) * loc_p.get(loc_x_dim - 1, j));
//             loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, j) * loc_p.get(loc_x_dim - 1, j);
//         }
//         loc_A_applied_to_p.set(0, 0, (-recv_p.get(2, 0) - loc_p.get(0+1, 0)) * inv_h_x_squared + (-recv_p.get(1, 0) - loc_p.get(0, 0+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + 0) * loc_p.get(0, 0));
//         loc_pAp += loc_A_applied_to_p.get(0, 0) * loc_p.get(0, 0);
//         loc_A_applied_to_p.set(0, loc_y_dim - 1, (-recv_p.get(2, loc_y_dim - 1) - loc_p.get(0+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(0, loc_y_dim - 1-1) - recv_p.get(0, 0)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1));
//         loc_pAp += loc_A_applied_to_p.get(0, loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1);
//         loc_A_applied_to_p.set(loc_x_dim - 1, 0, (-loc_p.get(loc_x_dim - 1-1, 0) - recv_p.get(3, 0)) * inv_h_x_squared + (-recv_p.get(1, loc_x_dim - 1) - loc_p.get(loc_x_dim - 1, 0+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + 0) * loc_p.get(loc_x_dim -1, 0));
//         loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, 0) * loc_p.get(loc_x_dim - 1, 0);
//         loc_A_applied_to_p.set(loc_x_dim - 1, loc_y_dim - 1, (-loc_p.get(loc_x_dim - 1-1, loc_y_dim - 1) - recv_p.get(3, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, loc_y_dim - 1-1) - recv_p.get(0, loc_x_dim - 1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1));
//         loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1);

//         loc_pAp *= weight;

//         MPI_Barrier(grid);
//         MPI_Allreduce(&loc_pAp, &global_pAp, 1, MPI_DOUBLE, MPI_SUM, grid);
//         alpha = global_zr_next / global_pAp;

    
//         loc_iteration_no++;
//         if(loc_iteration_no > max_iteration_no){
//             break;
//         }
//         loc_error_sq = pow(alpha, 2) * loc_pp;
//         MPI_Barrier(grid);
//         MPI_Allreduce(&loc_error_sq, &global_error_sq, 1, MPI_DOUBLE, MPI_SUM, grid);
//     }

//     int global_iteration_no = 1;
//     MPI_Barrier(grid);
//     MPI_Allreduce(&loc_iteration_no, &global_iteration_no, 1, MPI_INT, MPI_MAX, grid);

//     Matrix<double> w(N_x + 1, N_y + 1);

//     if(rank != 0){
//         MPI_Send(loc_w.get_ptr(0,0), loc_x_dim * loc_y_dim, MPI_DOUBLE, 0, 1, grid);
//     }

//     int no_of_procs;
//     std::vector<double> recv_w;
//     if(rank == 0){
//         iteration_no = global_iteration_no;
//         MPI_Comm_size(grid, &no_of_procs);
//         for(int proc = 1; proc < no_of_procs; proc++){
//             MPI_Cart_coords(grid, proc, 2, coords);
//             int x_proc_min = get_x_range_min(coords[0]);
//             int x_proc_max = get_x_range_max(coords[0]);
//             int y_proc_min = get_y_range_min(coords[1]);
//             int y_proc_max = get_y_range_max(coords[1]);
//             int proc_x_dim = x_proc_max - x_proc_min + 1;
//             int proc_y_dim = y_proc_max - y_proc_min + 1;
//             recv_w.reserve(proc_x_dim * proc_y_dim);
//             MPI_Recv(&recv_w[0], proc_x_dim * proc_y_dim, MPI_DOUBLE, proc, 1, grid, MPI_STATUS_IGNORE);

//             for(int i = 0; i < proc_x_dim; i++){
//                 for(int j = 0; j < proc_y_dim; j++){
//                     w.set(x_proc_min + i, y_proc_min + j, recv_w[i * proc_y_dim + j]);
//                 }
//             }
//         }
//         for(int i = 0; i < loc_x_dim; i++){
//             for(int j = 0; j < loc_y_dim; j++){
//                 w.set(x_range_min + i, y_range_min + j, loc_w.get(i, j));
//             }
//         }
//     }


//     return w;
// }

// Matrix<double> EqSolver::solve_straightforward_hybrid(double precision, size_t &iteration_no)
// {
//     MPI_Comm grid;
//     int dims[2] = {no_of_divisions_x, no_of_divisions_y};
//     int periods[2] = {0, 0};
//     int coords[2];
//     int neighbours_ranks[4];
//     int x_range_min;
//     int x_range_max;
//     int y_range_min;
//     int y_range_max;
//     int loc_x_dim;
//     int loc_y_dim;
//     MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    
//     int rank;
//     MPI_Comm_rank(grid, &rank);

//     MPI_Cart_coords(grid, rank, 2, coords);

//     MPI_Cart_shift(grid, 1, 1, &neighbours_ranks[1], &neighbours_ranks[0]);
//     MPI_Cart_shift(grid, 0, 1, &neighbours_ranks[2], &neighbours_ranks[3]);

//     x_range_min = get_x_range_min(coords[0]);
//     x_range_max = get_x_range_max(coords[0]);
//     y_range_min = get_y_range_min(coords[1]);
//     y_range_max = get_y_range_max(coords[1]);
//     loc_x_dim = x_range_max - x_range_min + 1;
//     loc_y_dim = y_range_max - y_range_min + 1;

//     Matrix<double> loc_r(loc_x_dim, loc_y_dim);
//     Matrix<double> loc_w(loc_x_dim, loc_y_dim);
//     Matrix<double> loc_p(loc_x_dim, loc_y_dim);
//     Matrix<double> loc_A_applied_to_p(loc_x_dim, loc_y_dim);
//     double alpha;
//     double beta;

//     double loc_zr_actual = 0;
//     double loc_zr_next = 0;
//     double loc_error_sq = 0;
    
//     double loc_pAp = 0;
//     double loc_pp = 0;
//     double weight = h_x * h_y;
//     double inv_h_x_squared = 1.0 / pow(h_x, 2);
//     double inv_h_y_squared = 1.0 / pow(h_y, 2);

//     int max_iteration_no = (N_x - 1) * (N_y - 1);

//     // r = B - A(w);
//     // p = hadamard_inverse(D, r);
//     // pp = sc_prod(p, p);
//     // zr_actual = sc_prod(p, r);
//     #pragma omp parallel for reduction(+ : loc_pp, loc_zr_actual)
//     for(int i = 0; i < loc_x_dim; i++){
//         for (int j = 0; j < loc_y_dim; j++){
//             loc_r.set(i, j, B.get(x_range_min + i, y_range_min + j));
//             loc_p.set(i, j, loc_r.get(i, j) / D.get(x_range_min + i, y_range_min + j));
//             loc_pp += loc_p.get(i, j) * loc_p.get(i, j);
//             loc_zr_actual += loc_p.get(i, j) * loc_r.get(i, j);
//         }
//     }
//     loc_pp *= weight;
//     loc_zr_actual *= weight;
    
//     int buf_len = std::max(get_x_range_max(0)+1, get_y_range_max(0)+1);
//     Matrix<double> send_p(4, buf_len);
//     Matrix<double> recv_p(4, buf_len);
//     #pragma omp parallel for
//     for(int i = 0; i < loc_x_dim; i++){
//         send_p.set(0, i, loc_p.get(i, loc_y_dim - 1));
//         send_p.set(1, i, loc_p.get(i, 0));
//     }
//     #pragma omp parallel for
//     for(int j = 0; j < loc_y_dim; j++){
//         send_p.set(2, j, loc_p.get(0, j));
//         send_p.set(3, j, loc_p.get(loc_x_dim - 1, j));
//     }

//     MPI_Request send_p_requests[4] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};
//     MPI_Request recv_p_requests[4] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};

//     // A_applied_to_p = A(p);
//     for(int k = 0; k <= 3; k++){
//         MPI_Isend(send_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &send_p_requests[k]);
//         MPI_Irecv(recv_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &recv_p_requests[k]);
//     }

//     for(int i = 1; i < loc_x_dim - 1; i++){
//         for(int j = 1; j < loc_y_dim - 1; j++){
//             loc_A_applied_to_p.set(i, j, (-loc_p.get(i-1, j) - loc_p.get(i+1, j)) * inv_h_x_squared + (-loc_p.get(i, j-1) - loc_p.get(i, j+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + j) * loc_p.get(i, j));
//             loc_pAp += loc_A_applied_to_p.get(i, j) * loc_p.get(i, j);
//         }
//     }
//     MPI_Waitall(4, send_p_requests, MPI_STATUSES_IGNORE);
//     MPI_Waitall(4, recv_p_requests, MPI_STATUSES_IGNORE);

    
//     #pragma omp parallel for reduction (+ : loc_pAp)
//     for(int i = 1; i < loc_x_dim - 1; i++){
//         loc_A_applied_to_p.set(i, loc_y_dim - 1, (-loc_p.get(i-1, loc_y_dim - 1) - loc_p.get(i+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(i, loc_y_dim - 1-1) - recv_p.get(0, i)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1));
//         loc_pAp += loc_A_applied_to_p.get(i, loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1);
//         loc_A_applied_to_p.set(i, 0, (-loc_p.get(i-1, 0) - loc_p.get(i+1, 0)) * inv_h_x_squared + (-recv_p.get(1, i) - loc_p.get(i, 0+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + 0) * loc_p.get(i, 0));
//         loc_pAp += loc_A_applied_to_p.get(i, 0) * loc_p.get(i, 0);
//     }
//     #pragma omp parallel for reduction (+ : loc_pAp)
//     for(int j = 1; j < loc_y_dim - 1; j++){
//         loc_A_applied_to_p.set(0, j, (-recv_p.get(2, j) - loc_p.get(0+1, j)) * inv_h_x_squared + (-loc_p.get(0, j-1) - loc_p.get(0, j+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + j) * loc_p.get(0, j));
//         loc_pAp += loc_A_applied_to_p.get(0, j) * loc_p.get(0, j);
//         loc_A_applied_to_p.set(loc_x_dim - 1, j, (-loc_p.get(loc_x_dim - 1-1, j) - recv_p.get(3, j)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, j-1) - loc_p.get(loc_x_dim - 1, j+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + j) * loc_p.get(loc_x_dim - 1, j));
//         loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, j) * loc_p.get(loc_x_dim - 1, j);
//     }
//     loc_A_applied_to_p.set(0, 0, (-recv_p.get(2, 0) - loc_p.get(0+1, 0)) * inv_h_x_squared + (-recv_p.get(1, 0) - loc_p.get(0, 0+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + 0) * loc_p.get(0, 0));
//     loc_pAp += loc_A_applied_to_p.get(0, 0) * loc_p.get(0, 0);
//     loc_A_applied_to_p.set(0, loc_y_dim - 1, (-recv_p.get(2, loc_y_dim - 1) - loc_p.get(0+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(0, loc_y_dim - 1-1) - recv_p.get(0, 0)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1));
//     loc_pAp += loc_A_applied_to_p.get(0, loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1);
//     loc_A_applied_to_p.set(loc_x_dim - 1, 0, (-loc_p.get(loc_x_dim - 1-1, 0) - recv_p.get(3, 0)) * inv_h_x_squared + (-recv_p.get(1, loc_x_dim - 1) - loc_p.get(loc_x_dim - 1, 0+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + 0) * loc_p.get(loc_x_dim -1, 0));
//     loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, 0) * loc_p.get(loc_x_dim - 1, 0);
//     loc_A_applied_to_p.set(loc_x_dim - 1, loc_y_dim - 1, (-loc_p.get(loc_x_dim - 1-1, loc_y_dim - 1) - recv_p.get(3, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, loc_y_dim - 1-1) - recv_p.get(0, loc_x_dim - 1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1));
//     loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1);

//     loc_pAp *= weight;
    
//     double global_zr_actual = 0;
//     double global_pAp = 0;
//     MPI_Barrier(grid);
//     MPI_Allreduce(&loc_zr_actual, &global_zr_actual, 1, MPI_DOUBLE, MPI_SUM, grid);
//     MPI_Allreduce(&loc_pAp, &global_pAp, 1, MPI_DOUBLE, MPI_SUM, grid);
    
//     alpha = global_zr_actual / global_pAp;
    
//     loc_error_sq = pow(alpha, 2) * loc_pp;
//     double global_error_sq = 0;
//     MPI_Barrier(grid);
//     MPI_Allreduce(&loc_error_sq, &global_error_sq, 1, MPI_DOUBLE, MPI_SUM, grid);

//     double global_zr_next = 0;
//     int loc_iteration_no = 1;
//     while(global_error_sq > precision * precision){
//         // if(rank == 0){
//         //     std::fprintf(this->error_data, "%.10f\n", sqrt(global_error_sq));
//         // }
//         loc_zr_next = 0;
//         #pragma omp parallel for reduction(+ : loc_zr_next)
//         for(int i = 0; i < loc_x_dim; i++){
//             for(int j = 0; j < loc_y_dim; j++){
//                 loc_w.set(i, j, loc_w.get(i, j) + alpha * loc_p.get(i, j));
//                 loc_r.set(i, j, loc_r.get(i, j) - alpha * loc_A_applied_to_p.get(i, j));
//                 loc_zr_next += loc_r.get(i, j) / D.get(x_range_min + i, y_range_min + j) * loc_r.get(i, j); 
//             }
//         }
//         loc_zr_next *= weight;
//         MPI_Barrier(grid);
//         MPI_Allreduce(&loc_zr_next, &global_zr_next, 1, MPI_DOUBLE, MPI_SUM, grid);


//         beta = global_zr_next / global_zr_actual;
//         global_zr_actual = global_zr_next;

//         loc_pAp = 0;
//         loc_pp = 0;


//         #pragma omp parallel for reduction(+ : loc_pp)
//         for(int i = 0; i < loc_x_dim; i++){
//             for(int j = 0; j < loc_y_dim; j++){
//                 loc_p.set(i, j, loc_r.get(i, j) / D.get(x_range_min + i, y_range_min + j) + beta * loc_p.get(i, j));
//                 loc_pp += loc_p.get(i, j) * loc_p.get(i, j);
//             }
//         }
//         loc_pp *= weight;

//         #pragma omp parallel for
//         for(int i = 0; i < loc_x_dim; i++){
//             send_p.set(0, i, loc_p.get(i, loc_y_dim - 1));
//             send_p.set(1, i, loc_p.get(i, 0));
//         }
//         #pragma omp parallel for
//         for(int j = 0; j < loc_y_dim; j++){
//             send_p.set(2, j, loc_p.get(0, j));
//             send_p.set(3, j, loc_p.get(loc_x_dim - 1, j));
//         }

//         for(int k = 0; k <= 3; k++){
//             MPI_Isend(send_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &send_p_requests[k]);
//             MPI_Irecv(recv_p.get_ptr(k, 0), buf_len, MPI_DOUBLE, neighbours_ranks[k], 0, grid, &recv_p_requests[k]);
//         }

//         #pragma omp parallel for reduction(+ : loc_pAp)
//         for(int i = 1; i < loc_x_dim - 1; i++){
//             for(int j = 1; j < loc_y_dim - 1; j++){
//                 loc_A_applied_to_p.set(i, j, (-loc_p.get(i-1, j) - loc_p.get(i+1, j)) * inv_h_x_squared + (-loc_p.get(i, j-1) - loc_p.get(i, j+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + j) * loc_p.get(i, j));
//                 loc_pAp += loc_A_applied_to_p.get(i, j) * loc_p.get(i, j);
//             }
//         }
//         MPI_Waitall(4, send_p_requests, MPI_STATUSES_IGNORE);
//         MPI_Waitall(4, recv_p_requests, MPI_STATUSES_IGNORE);
        
//         #pragma omp parallel for reduction(+ : loc_pAp)
//         for(int i = 1; i < loc_x_dim - 1; i++){
//             loc_A_applied_to_p.set(i, loc_y_dim - 1, (-loc_p.get(i-1, loc_y_dim - 1) - loc_p.get(i+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(i, loc_y_dim - 1-1) - recv_p.get(0, i)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1));
//             loc_pAp += loc_A_applied_to_p.get(i, loc_y_dim - 1) * loc_p.get(i, loc_y_dim - 1);
//             loc_A_applied_to_p.set(i, 0, (-loc_p.get(i-1, 0) - loc_p.get(i+1, 0)) * inv_h_x_squared + (-recv_p.get(1, i) - loc_p.get(i, 0+1)) * inv_h_y_squared + D.get(x_range_min + i, y_range_min + 0) * loc_p.get(i, 0));
//             loc_pAp += loc_A_applied_to_p.get(i, 0) * loc_p.get(i, 0);
//         }
//         #pragma omp parallel for reduction(+ : loc_pAp)
//         for(int j = 1; j < loc_y_dim - 1; j++){
//             loc_A_applied_to_p.set(0, j, (-recv_p.get(2, j) - loc_p.get(0+1, j)) * inv_h_x_squared + (-loc_p.get(0, j-1) - loc_p.get(0, j+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + j) * loc_p.get(0, j));
//             loc_pAp += loc_A_applied_to_p.get(0, j) * loc_p.get(0, j);
//             loc_A_applied_to_p.set(loc_x_dim - 1, j, (-loc_p.get(loc_x_dim - 1-1, j) - recv_p.get(3, j)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, j-1) - loc_p.get(loc_x_dim - 1, j+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + j) * loc_p.get(loc_x_dim - 1, j));
//             loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, j) * loc_p.get(loc_x_dim - 1, j);
//         }
//         loc_A_applied_to_p.set(0, 0, (-recv_p.get(2, 0) - loc_p.get(0+1, 0)) * inv_h_x_squared + (-recv_p.get(1, 0) - loc_p.get(0, 0+1)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + 0) * loc_p.get(0, 0));
//         loc_pAp += loc_A_applied_to_p.get(0, 0) * loc_p.get(0, 0);
//         loc_A_applied_to_p.set(0, loc_y_dim - 1, (-recv_p.get(2, loc_y_dim - 1) - loc_p.get(0+1, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(0, loc_y_dim - 1-1) - recv_p.get(0, 0)) * inv_h_y_squared + D.get(x_range_min + 0, y_range_min + loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1));
//         loc_pAp += loc_A_applied_to_p.get(0, loc_y_dim - 1) * loc_p.get(0, loc_y_dim - 1);
//         loc_A_applied_to_p.set(loc_x_dim - 1, 0, (-loc_p.get(loc_x_dim - 1-1, 0) - recv_p.get(3, 0)) * inv_h_x_squared + (-recv_p.get(1, loc_x_dim - 1) - loc_p.get(loc_x_dim - 1, 0+1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + 0) * loc_p.get(loc_x_dim -1, 0));
//         loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, 0) * loc_p.get(loc_x_dim - 1, 0);
//         loc_A_applied_to_p.set(loc_x_dim - 1, loc_y_dim - 1, (-loc_p.get(loc_x_dim - 1-1, loc_y_dim - 1) - recv_p.get(3, loc_y_dim - 1)) * inv_h_x_squared + (-loc_p.get(loc_x_dim - 1, loc_y_dim - 1-1) - recv_p.get(0, loc_x_dim - 1)) * inv_h_y_squared + D.get(x_range_min + loc_x_dim - 1, y_range_min + loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1));
//         loc_pAp += loc_A_applied_to_p.get(loc_x_dim - 1, loc_y_dim - 1) * loc_p.get(loc_x_dim - 1, loc_y_dim - 1);

//         loc_pAp *= weight;

//         MPI_Barrier(grid);
//         MPI_Allreduce(&loc_pAp, &global_pAp, 1, MPI_DOUBLE, MPI_SUM, grid);
//         alpha = global_zr_next / global_pAp;

    
//         loc_iteration_no++;
//         if(loc_iteration_no > max_iteration_no){
//             break;
//         }
//         loc_error_sq = pow(alpha, 2) * loc_pp;
//         MPI_Barrier(grid);
//         MPI_Allreduce(&loc_error_sq, &global_error_sq, 1, MPI_DOUBLE, MPI_SUM, grid);
//     }

//     int global_iteration_no = 1;
//     MPI_Barrier(grid);
//     MPI_Allreduce(&loc_iteration_no, &global_iteration_no, 1, MPI_INT, MPI_MAX, grid);

//     Matrix<double> w(N_x + 1, N_y + 1);

//     if(rank != 0){
//         MPI_Send(loc_w.get_ptr(0,0), loc_x_dim * loc_y_dim, MPI_DOUBLE, 0, 1, grid);
//     }

//     int no_of_procs;
//     std::vector<double> recv_w;
//     if(rank == 0){
//         iteration_no = global_iteration_no;
//         MPI_Comm_size(grid, &no_of_procs);
//         for(int proc = 1; proc < no_of_procs; proc++){
//             MPI_Cart_coords(grid, proc, 2, coords);
//             int x_proc_min = get_x_range_min(coords[0]);
//             int x_proc_max = get_x_range_max(coords[0]);
//             int y_proc_min = get_y_range_min(coords[1]);
//             int y_proc_max = get_y_range_max(coords[1]);
//             int proc_x_dim = x_proc_max - x_proc_min + 1;
//             int proc_y_dim = y_proc_max - y_proc_min + 1;
//             recv_w.reserve(proc_x_dim * proc_y_dim);
//             MPI_Recv(&recv_w[0], proc_x_dim * proc_y_dim, MPI_DOUBLE, proc, 1, grid, MPI_STATUS_IGNORE);

//             #pragma omp parallel for
//             for(int i = 0; i < proc_x_dim; i++){
//                 for(int j = 0; j < proc_y_dim; j++){
//                     w.set(x_proc_min + i, y_proc_min + j, recv_w[i * proc_y_dim + j]);
//                 }
//             }
//         }
//         #pragma omp parallel for
//         for(int i = 0; i < loc_x_dim; i++){
//             for(int j = 0; j < loc_y_dim; j++){
//                 w.set(x_range_min + i, y_range_min + j, loc_w.get(i, j));
//             }
//         }
//     }


//     return w;
// }
