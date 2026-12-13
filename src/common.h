#ifndef COMMON_H
#define COMMON_H

#include <semaphore.h>

#define NUM_WORKERS   6
#define FAST_WORKERS  2
#define SLOW_WORKERS  4
#define MAX_TASKS     500
#define NUM_FEATURES  4

typedef struct {
    int id;
    int task_type;        // 0..3
    int input_size;       // KB
    int flag_io;          // 0 or 1
    int flag_batch;       // 0 or 1
    int true_label;       // 0 = quick, 1 = heavy (ground truth)
    int predicted_lane;   // 0 = fast lane, 1 = slow lane, -1 = round-robin
    int work_ms;          // Simulated execution duration in ms
    int inter_arrival_ms; // Delay before next task arrives
    double arrival_time;  // Absolute timestamp at dispatch
} Task;

typedef struct {
    int id;
    int worker_id;
    int true_label;
    int predicted_lane;
    int work_ms;
    double wait_time;
    double turnaround_time;
    double finish_rel;    // Completion time relative to simulation start
} TaskResult;

typedef struct {
    int completed_tasks;
    double sim_start;
    TaskResult results[MAX_TASKS];

    sem_t stats_mutex;     // Protects shared stats & results array
    sem_t fast_lane_mutex; // Controls worker queue access on the fast lane pipe
    sem_t slow_lane_mutex; // Controls worker queue access on the slow lane pipe
} SharedMemory;

typedef struct {
    double mean[NUM_FEATURES];
    double scale[NUM_FEATURES];
    double weights[NUM_FEATURES];
    double bias;
} LogisticModel;

#endif
