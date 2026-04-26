#pragma once
#include <sys/mman.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>

static void*
PlatformVirtualReserve(size_t size) {
    return mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}

static void*
PlatformVirtualCommit(void* address, size_t size) {
    mprotect(address, size, PROT_READ | PROT_WRITE);
    return address;
}

static bool
PlatformVirtualFree(void* address, size_t size) {
    return munmap(address, size) == 0;
}

static int
PlatformPageSize() {
    return getpagesize();
}
