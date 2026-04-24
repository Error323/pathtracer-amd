#pragma once
#include "platform_linux.h"
#include <cassert>
#include <cstring>
#include <cstdint>

#define KiB(x) ((int64_t)(x) * 1024)
#define MiB(x) ((int64_t)(x) * 1024 * 1024)
#define GiB(x) ((int64_t)(x) * 1024 * 1024 * 1024)

template <typename T>
static T AlignPow2(T v, T a) {
    return (v + (a - 1)) & ~(a - 1);
}

#define ARENA_HEADER_SIZE ((int64_t)64)

struct Arena {
    Arena   *prev;
    Arena   *current;
    int64_t  reserved;
    int64_t  init_committed;
    int64_t  committed;
    int64_t  pos;
};

static Arena *ArenaAlloc(int64_t reserved, int64_t committed) {
    assert(reserved >= committed);
    assert(committed >= ARENA_HEADER_SIZE);
    int64_t pagesize = PlatformPageSize();
    reserved  = AlignPow2(reserved, pagesize);
    committed = AlignPow2(committed, pagesize);
    void *memory = PlatformVirtualReserve(reserved);
    PlatformVirtualCommit(memory, committed);

    Arena *arena = (Arena *)memory;
    arena->prev = nullptr;
    arena->current = arena;
    arena->reserved = reserved;
    arena->init_committed = committed;
    arena->committed = committed;
    arena->pos = AlignPow2((int64_t)sizeof(Arena), ARENA_HEADER_SIZE);
#ifndef NDEBUG
    uint8_t *ptr = (uint8_t *)arena->current + arena->pos;
    memset(ptr, 0, committed - arena->pos);
#endif
    return arena;
}

template <typename T>
static T *ArenaPush(Arena *holder, uint64_t n = 1) {
    Arena *arena = holder->current;
    int64_t bytes = (int64_t)(n * sizeof(T));
    assert(bytes + ARENA_HEADER_SIZE <= arena->reserved);

    // Current arena is full — allocate a new one and chain it
    if (arena->pos + bytes > arena->reserved) {
        Arena *next = ArenaAlloc(arena->reserved, arena->init_committed);
        next->prev = holder->current;
        holder->current = next->current;
        arena = next;
    }

    // Out of committed memory — commit more pages from OS
    if (arena->pos + bytes > arena->committed) {
        int64_t pagesize = PlatformPageSize();
        int64_t aligned_bytes =
            AlignPow2(arena->pos + bytes, pagesize) - arena->committed;
        PlatformVirtualCommit((uint8_t *)arena->current + arena->committed,
                              aligned_bytes);
        arena->committed += aligned_bytes;
    }

    uint8_t *ptr = (uint8_t *)arena->current + arena->pos;
    arena->pos += bytes;
    return (T *)ptr;
}

template <typename T>
static T *ArenaPushAligned(Arena *holder, uint64_t n, int64_t alignment) {
    holder->current->pos = AlignPow2(holder->current->pos, alignment);
    return ArenaPush<T>(holder, n);
}

template <typename T>
static void ArenaPop(Arena *holder, uint32_t n = 1) {
    Arena *arena = holder->current;
    int64_t bytes = (int64_t)(n * sizeof(T));
    assert(bytes + ARENA_HEADER_SIZE <= arena->pos);
    arena->pos -= bytes;
#ifndef NDEBUG
    uint8_t *ptr = (uint8_t *)arena + arena->pos;
    memset(ptr, 0, bytes);
#endif
}

static void ArenaFree(Arena *arena) {
    for (Arena *c = arena->current, *p = nullptr; c != nullptr; c = p) {
        p = c->prev;
        PlatformVirtualFree(c->current, c->reserved);
    }
}
