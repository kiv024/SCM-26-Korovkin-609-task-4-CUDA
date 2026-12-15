import numpy as np
import matplotlib.pyplot as plt

file_path = r"./computation_result_128_128_0.txt"
# error_path = r"./build/error_data.txt"
# diff_path = r"./build/diff_data.txt"
error_path = r"./error_data.txt"
diff_path = r"./diff_data.txt"
# file_path = r"./build/computation_result_800_1200_4.txt"

N_x = 128
N_y = 128
x_min = -0.1
x_max = 1.1
y_min = -1.1
y_max = 1.1
h_x = (x_max - x_min) / N_x
h_y = (y_max - y_min) / N_y


def solution_data_reader(file_path):
    data = np.empty((N_x + 1, N_y + 1))
    with open(file_path) as file:
        time, iteration_no = file.readline().split()
        time = float(time)
        iteration_no = int(iteration_no)
        for i in range(N_x + 1):
            data[i, :] = list(map(float, file.readline().split()))
    return time, iteration_no, data

def error_data_reader(error_path):
    data = []
    with open(error_path) as file:
        while line := file.readline():
            data.append(float(line))
    data = np.array(data)
    return data

def difference_data_reader(diff_path, abs_ = False):
    result = []
    with open(diff_path) as file:
        data = np.empty((N_x + 1, N_y + 1))
        i = 0
        while line := file.readline():
            if line != "\n":
                if not abs_:
                    data[i, :] = list(map(float, line.split()))
                else:
                     data[i, :] = list(map(lambda x: abs(float(x)), line.split()))
                i += 1
            else:
                result.append(data)
                data = np.empty((N_x + 1, N_y + 1))
                i = 0
    return result


def plot_solution(data):
    fig, ax = plt.subplots()
    image = ax.imshow(data.T, cmap = "RdYlBu", extent = (x_min, x_max, y_min, y_max), origin = "lower")
    ax.set_aspect('equal')
    fig.colorbar(image)
    plt.show()

def plot_error(error_data):
    n = len(error_data)+1
    plt.plot(range(1, n), error_data)
    plt.hlines(1e-8, 1, n, colors="red")
    plt.show()

def plot_diff(diff_data):
    for data in diff_data:
        plot_solution(data)


def is_inside(x, y):
    if (0 < x and x < 1 and pow(y, 2) < x) or (abs(x-1)<1e-9 and -1 < y and y < 1):
        return 1
    if pow(y, 2) > x or x > 1 or x < 0:
        return -1
    return 1

def make_region():
    data = np.empty((N_x + 1, N_y + 1))
    for i in range(N_x + 1):
        for j in range(N_y + 1):
            data[i, j] = is_inside(x_min + i * h_x, y_min + j * h_y)
    return data




if __name__ == "__main__":
    time, iteration_no, data = solution_data_reader(file_path)
    plot_solution(data)

    # error_data = error_data_reader(error_path)
    # plot_error(error_data)

    # diff_data = difference_data_reader(diff_path, False)
    # plot_diff(diff_data[1:])

    # plot_solution(make_region())

    # plot_acceleration()


