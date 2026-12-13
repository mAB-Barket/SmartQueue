#ifndef COMMON_H
#define COMMON_H

#include <semaphore.h>

#define NUM_WORKERS 4

typedef struct {
    int id;
    int task_type;       // 0 = quick, 1 = heavy (true label for evaluation)
    int input_size;      // Feature for the AI classifier later
    int work_ms;         // Simulated CPU/IO duration in milliseconds
    double arrival_time; // Timestamp when dispatched
} Task;

typedef struct {
    int completed_tasks;
    double total_wait_time;
    double total_turnaround_time;
    sem_t mutex;         // Process-shared semaphore protecting stats
} SharedStats;

#endif
