#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "common.h"

typedef enum {
    MODE_RR,
    MODE_RANDOM,
    MODE_SMART,
    MODE_RULE
} RouteMode;

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static void sleep_ms(int ms) {
    if (ms <= 0) return;
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

static int load_model(const char *path, LogisticModel *m) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        perror("fopen model_params");
        return -1;
    }
    for (int i = 0; i < NUM_FEATURES; i++) {
        if (fscanf(fp, "%lf", &m->mean[i]) != 1) { fclose(fp); return -1; }
    }
    for (int i = 0; i < NUM_FEATURES; i++) {
        if (fscanf(fp, "%lf", &m->scale[i]) != 1) { fclose(fp); return -1; }
    }
    for (int i = 0; i < NUM_FEATURES; i++) {
        if (fscanf(fp, "%lf", &m->weights[i]) != 1) { fclose(fp); return -1; }
    }
    if (fscanf(fp, "%lf", &m->bias) != 1) { fclose(fp); return -1; }
    fclose(fp);
    return 0;
}

static int predict_logistic(const LogisticModel *m, const Task *t) {
    double x[NUM_FEATURES] = {
        (double)t->task_type,
        (double)t->input_size,
        (double)t->flag_io,
        (double)t->flag_batch
    };
    double z = m->bias;
    for (int i = 0; i < NUM_FEATURES; i++) {
        double scaled = (x[i] - m->mean[i]) / m->scale[i];
        z += m->weights[i] * scaled;
    }
    double prob = 1.0 / (1.0 + exp(-z));
    return (prob >= 0.5) ? 1 : 0; // 1 = Slow Lane (heavy), 0 = Fast Lane (quick)
}

static int load_workload(const char *path, Task *tasks, int max_tasks) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        perror("fopen workload");
        return -1;
    }
    char line[256];
    if (!fgets(line, sizeof(line), fp)) { // Skip CSV header
        fclose(fp);
        return -1;
    }

    int count = 0;
    while (count < max_tasks && fgets(line, sizeof(line), fp)) {
        Task *t = &tasks[count];
        int fields = sscanf(line, "%d,%d,%d,%d,%d,%d,%d,%d",
                            &t->id, &t->task_type, &t->input_size,
                            &t->flag_io, &t->flag_batch, &t->true_label,
                            &t->work_ms, &t->inter_arrival_ms);
        if (fields == 8) {
            t->predicted_lane = -1;
            t->arrival_time = 0.0;
            count++;
        }
    }
    fclose(fp);
    return count;
}

static ssize_t read_task_safe(int fd, Task *task) {
    ssize_t n;
    do {
        n = read(fd, task, sizeof(Task));
    } while (n == -1 && errno == EINTR);
    return n;
}

static void worker_loop(int worker_id, int read_fd, sem_t *lane_mutex, SharedMemory *shm) {
    Task task;
    while (1) {
        if (lane_mutex != NULL) {
            sem_wait(lane_mutex);
        }
        ssize_t n = read_task_safe(read_fd, &task);
        if (lane_mutex != NULL) {
            sem_post(lane_mutex);
        }

        if (n != sizeof(Task)) {
            break; // Pipe closed (EOF)
        }

        double start_time = get_time_sec();
        double wait_time = start_time - task.arrival_time;

        // Simulate executing the task
        sleep_ms(task.work_ms);

        double finish_time = get_time_sec();
        double turnaround_time = finish_time - task.arrival_time;

        // Store per-task result safely in shared memory
        sem_wait(&shm->stats_mutex);
        if (shm->completed_tasks < MAX_TASKS) {
            int idx = shm->completed_tasks++;
            shm->results[idx].id = task.id;
            shm->results[idx].worker_id = worker_id;
            shm->results[idx].true_label = task.true_label;
            shm->results[idx].predicted_lane = task.predicted_lane;
            shm->results[idx].work_ms = task.work_ms;
            shm->results[idx].wait_time = wait_time;
            shm->results[idx].turnaround_time = turnaround_time;
            shm->results[idx].finish_rel = finish_time - shm->sim_start;
        }
        sem_post(&shm->stats_mutex);
    }
}

static void save_results_csv(const char *path, const SharedMemory *shm) {
    FILE *fp = fopen(path, "w");
    if (!fp) {
        perror("fopen output_csv");
        return;
    }
    fprintf(fp, "id,worker_id,true_label,predicted_lane,work_ms,wait_time,turnaround_time,finish_rel\n");
    for (int i = 0; i < shm->completed_tasks; i++) {
        const TaskResult *r = &shm->results[i];
        fprintf(fp, "%d,%d,%d,%d,%d,%.6f,%.6f,%.6f\n",
                r->id, r->worker_id, r->true_label, r->predicted_lane,
                r->work_ms, r->wait_time, r->turnaround_time, r->finish_rel);
    }
    fclose(fp);
}

int main(int argc, char *argv[]) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <rr|random|smart|rule> <workload_csv> <model_txt> <output_csv>\n", argv[0]);
        return 1;
    }

    RouteMode mode;
    if (strcmp(argv[1], "rr") == 0)          mode = MODE_RR;
    else if (strcmp(argv[1], "random") == 0) mode = MODE_RANDOM;
    else if (strcmp(argv[1], "smart") == 0)  mode = MODE_SMART;
    else if (strcmp(argv[1], "rule") == 0)   mode = MODE_RULE;
    else {
        fprintf(stderr, "Unknown mode: %s (use rr, random, smart, or rule)\n", argv[1]);
        return 1;
    }

    Task tasks[MAX_TASKS];
    int total_tasks = load_workload(argv[2], tasks, MAX_TASKS);
    if (total_tasks <= 0) {
        fprintf(stderr, "Failed to load workload from %s\n", argv[2]);
        return 1;
    }

    LogisticModel model;
    if (mode == MODE_SMART) {
        if (load_model(argv[3], &model) != 0) {
            fprintf(stderr, "Failed to load model parameters from %s\n", argv[3]);
            return 1;
        }
    }

    // 1. Allocate Shared Memory for results and semaphores
    SharedMemory *shm = mmap(NULL, sizeof(SharedMemory),
                             PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    memset(shm, 0, sizeof(SharedMemory));

    // 2. Initialize process-shared semaphores
    sem_init(&shm->stats_mutex, 1, 1);
    sem_init(&shm->fast_lane_mutex, 1, 1);
    sem_init(&shm->slow_lane_mutex, 1, 1);

    srand(42); // Reproducible random routing baseline
    shm->sim_start = get_time_sec();

    if (mode == MODE_RR) {
        // --- SETUP 1: Plain Round-Robin (No Lanes, 1 Pipe per Worker) ---
        int rr_pipes[NUM_WORKERS][2];
        for (int w = 0; w < NUM_WORKERS; w++) {
            if (pipe(rr_pipes[w]) != 0) { perror("pipe"); return 1; }
        }

        for (int w = 0; w < NUM_WORKERS; w++) {
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); return 1; }
            if (pid == 0) {
                for (int j = 0; j < NUM_WORKERS; j++) {
                    close(rr_pipes[j][1]);
                    if (j != w) close(rr_pipes[j][0]);
                }
                worker_loop(w, rr_pipes[w][0], NULL, shm);
                close(rr_pipes[w][0]);
                _exit(0);
            }
        }

        for (int w = 0; w < NUM_WORKERS; w++) close(rr_pipes[w][0]);

        for (int i = 0; i < total_tasks; i++) {
            tasks[i].predicted_lane = -1;
            tasks[i].arrival_time = get_time_sec();
            int target = i % NUM_WORKERS;
            if (write(rr_pipes[target][1], &tasks[i], sizeof(Task)) != sizeof(Task)) {
                perror("write rr");
            }
            sleep_ms(tasks[i].inter_arrival_ms);
        }

        for (int w = 0; w < NUM_WORKERS; w++) close(rr_pipes[w][1]);

    } else {
        // --- SETUPS 2 & 3: Two-Lane Architecture (Fast Lane + Slow Lane) ---
        int fast_pipe[2], slow_pipe[2];
        if (pipe(fast_pipe) != 0 || pipe(slow_pipe) != 0) {
            perror("pipe");
            return 1;
        }

        for (int w = 0; w < NUM_WORKERS; w++) {
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); return 1; }
            if (pid == 0) {
                if (w < FAST_WORKERS) {
                    // Fast-lane worker
                    close(fast_pipe[1]);
                    close(slow_pipe[0]);
                    close(slow_pipe[1]);
                    worker_loop(w, fast_pipe[0], &shm->fast_lane_mutex, shm);
                    close(fast_pipe[0]);
                } else {
                    // Slow-lane worker
                    close(slow_pipe[1]);
                    close(fast_pipe[0]);
                    close(fast_pipe[1]);
                    worker_loop(w, slow_pipe[0], &shm->slow_lane_mutex, shm);
                    close(slow_pipe[0]);
                }
                _exit(0);
            }
        }

        // Parent closes read ends
        close(fast_pipe[0]);
        close(slow_pipe[0]);

        for (int i = 0; i < total_tasks; i++) {
            int lane = 0;
            if (mode == MODE_RANDOM) {
                lane = rand() % 2;
            } else if (mode == MODE_SMART) {
                lane = predict_logistic(&model, &tasks[i]);
            } else if (mode == MODE_RULE) {
                lane = (tasks[i].task_type >= 2) ? 1 : 0;
            }

            tasks[i].predicted_lane = lane;
            tasks[i].arrival_time = get_time_sec();

            int write_fd = (lane == 0) ? fast_pipe[1] : slow_pipe[1];
            if (write(write_fd, &tasks[i], sizeof(Task)) != sizeof(Task)) {
                perror("write lane");
            }
            sleep_ms(tasks[i].inter_arrival_ms);
        }

        close(fast_pipe[1]);
        close(slow_pipe[1]);
    }

    // 3. Wait for all worker processes to finish
    for (int w = 0; w < NUM_WORKERS; w++) {
        wait(NULL);
    }
    double total_elapsed = get_time_sec() - shm->sim_start;

    // 4. Compute summary metrics
    double sum_wait = 0.0, sum_turn = 0.0;
    double quick_wait = 0.0, heavy_wait = 0.0;
    int quick_cnt = 0, heavy_cnt = 0, correct_preds = 0;
    double sum_eff = 0.0, sum_eff_sq = 0.0;

    for (int i = 0; i < shm->completed_tasks; i++) {
        TaskResult *r = &shm->results[i];
        sum_wait += r->wait_time;
        sum_turn += r->turnaround_time;

        if (r->true_label == 0) {
            quick_wait += r->wait_time;
            quick_cnt++;
        } else {
            heavy_wait += r->wait_time;
            heavy_cnt++;
        }

        if (r->predicted_lane == r->true_label) {
            correct_preds++;
        }

        // Efficiency = work_time / turnaround_time (used for Jain's Fairness Index)
        double eff = (r->work_ms / 1000.0) / r->turnaround_time;
        sum_eff += eff;
        sum_eff_sq += eff * eff;
    }

    int n = shm->completed_tasks;
    double jain_fairness = (sum_eff * sum_eff) / (n * sum_eff_sq);

    printf("\n=== Mode: %s ===\n", argv[1]);
    printf("Completed Tasks:      %d\n", n);
    printf("Total Elapsed Time:   %.3f s\n", total_elapsed);
    printf("Throughput:           %.2f tasks/sec\n", n / total_elapsed);
    printf("Avg Waiting Time:     %.4f s (Quick: %.4f s | Heavy: %.4f s)\n",
           sum_wait / n,
           quick_cnt ? quick_wait / quick_cnt : 0.0,
           heavy_cnt ? heavy_wait / heavy_cnt : 0.0);
    printf("Avg Turnaround Time:  %.4f s\n", sum_turn / n);
    printf("Fairness (Jain's):    %.4f (1.0 = perfectly fair)\n", jain_fairness);
    if (mode != MODE_RR) {
        printf("Routing Accuracy:     %.2f%%\n", (100.0 * correct_preds) / n);
    }

    save_results_csv(argv[4], shm);

    // 5. Cleanup
    sem_destroy(&shm->stats_mutex);
    sem_destroy(&shm->fast_lane_mutex);
    sem_destroy(&shm->slow_lane_mutex);
    munmap(shm, sizeof(SharedMemory));
    return 0;
}
