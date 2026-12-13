#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <time.h>
#include "common.h"

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static void sleep_ms(int ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

static void worker_loop(int worker_id, int read_fd, SharedStats *stats) {
    Task task;
    while (read(read_fd, &task, sizeof(Task)) == sizeof(Task)) {
        double start_time = get_time_sec();
        double wait_time = start_time - task.arrival_time;

        // Simulate executing the task
        sleep_ms(task.work_ms);

        double finish_time = get_time_sec();
        double turnaround_time = finish_time - task.arrival_time;

        // Protect shared memory updates with a semaphore
        sem_wait(&stats->mutex);
        stats->completed_tasks++;
        stats->total_wait_time += wait_time;
        stats->total_turnaround_time += turnaround_time;
        sem_post(&stats->mutex);

        printf("[Worker %d] Task %02d (%s, %dms) | Wait: %.3fs | Turnaround: %.3fs\n",
               worker_id, task.id,
               task.task_type == 1 ? "HEAVY" : "QUICK",
               task.work_ms, wait_time, turnaround_time);
        fflush(stdout);
    }
}

int main(void) {
    // 1. Create shared memory for stats
    SharedStats *stats = mmap(NULL, sizeof(SharedStats),
                              PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (stats == MAP_FAILED) {
        perror("mmap");
        return 1;
    }

    stats->completed_tasks = 0;
    stats->total_wait_time = 0.0;
    stats->total_turnaround_time = 0.0;

    // 2. Initialize process-shared semaphore (pshared = 1, initial value = 1)
    if (sem_init(&stats->mutex, 1, 1) != 0) {
        perror("sem_init");
        return 1;
    }

    // 3. Create one pipe per worker
    int pipes[NUM_WORKERS][2];
    for (int w = 0; w < NUM_WORKERS; w++) {
        if (pipe(pipes[w]) != 0) {
            perror("pipe");
            return 1;
        }
    }

    // 4. Spawn worker pool using fork()
    for (int w = 0; w < NUM_WORKERS; w++) {
        pid_t pid = fork();
        if (pid < 0) {
            perror("fork");
            return 1;
        }
        if (pid == 0) {
            // Child process: close unused pipe ends
            for (int j = 0; j < NUM_WORKERS; j++) {
                close(pipes[j][1]);
                if (j != w) {
                    close(pipes[j][0]);
                }
            }
            worker_loop(w, pipes[w][0], stats);
            close(pipes[w][0]);
            _exit(0);
        }
    }

    // Parent (Dispatcher): close all read ends
    for (int w = 0; w < NUM_WORKERS; w++) {
        close(pipes[w][0]);
    }

    // 5. Dispatch 20 mixed tasks using plain Round-Robin
    int total_tasks = 20;
    double sim_start = get_time_sec();

    for (int i = 0; i < total_tasks; i++) {
        Task t;
        t.id = i + 1;
        // Every 5th task is heavy (500ms); others are quick (20ms)
        if (i % 5 == 0) {
            t.task_type = 1;
            t.input_size = 5000;
            t.work_ms = 500;
        } else {
            t.task_type = 0;
            t.input_size = 100;
            t.work_ms = 20;
        }
        t.arrival_time = get_time_sec();

        int target_worker = i % NUM_WORKERS;
        if (write(pipes[target_worker][1], &t, sizeof(Task)) != sizeof(Task)) {
            perror("write");
        }
    }

    // Close all write ends so workers see EOF and exit after finishing
    for (int w = 0; w < NUM_WORKERS; w++) {
        close(pipes[w][1]);
    }

    // 6. Wait for all workers to finish
    for (int w = 0; w < NUM_WORKERS; w++) {
        wait(NULL);
    }

    double sim_end = get_time_sec();
    double elapsed = sim_end - sim_start;

    printf("\n=== Round-Robin Baseline Results ===\n");
    printf("Completed Tasks:      %d\n", stats->completed_tasks);
    printf("Total Elapsed Time:   %.3f s\n", elapsed);
    printf("Throughput:           %.2f tasks/sec\n", stats->completed_tasks / elapsed);
    printf("Avg Waiting Time:     %.3f s\n", stats->total_wait_time / stats->completed_tasks);
    printf("Avg Turnaround Time:  %.3f s\n", stats->total_turnaround_time / stats->completed_tasks);

    // Cleanup
    sem_destroy(&stats->mutex);
    munmap(stats, sizeof(SharedStats));
    return 0;
}
