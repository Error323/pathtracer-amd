template <typename T>
static T
AlignPow2(T v, T a) {
    return (v + (a - 1)) & ~(a - 1);
}

#define ARENA_HEADER_SIZE ((s64)64)

struct Arena {
    Arena* prev;
    Arena* current;
    s64 reserved;
    s64 init_committed;
    s64 committed;
    s64 pos;
};

static Arena*
ArenaAlloc(s64 reserved, s64 committed) {
    assert(reserved >= committed);
    assert(committed >= ARENA_HEADER_SIZE);
    s64 pagesize = PlatformPageSize();
    reserved = AlignPow2(reserved, pagesize);
    committed = AlignPow2(committed, pagesize);
    void* memory = PlatformVirtualReserve(reserved);
    PlatformVirtualCommit(memory, committed);

    Arena* arena = (Arena*)memory;
    arena->prev = nullptr;
    arena->current = arena;
    arena->reserved = reserved;
    arena->init_committed = committed;
    arena->committed = committed;
    arena->pos = AlignPow2((s64)sizeof(Arena), ARENA_HEADER_SIZE);
#ifndef NDEBUG
    u8* ptr = (u8*)arena->current + arena->pos;
    memset(ptr, 0, committed - arena->pos);
#endif
    return arena;
}

template <typename T>
static T*
ArenaPush(Arena* holder, u64 n = 1) {
    Arena* arena = holder->current;
    s64 bytes = (s64)(n * sizeof(T));
    assert(bytes + ARENA_HEADER_SIZE <= arena->reserved);

    // Current arena is full — allocate a new one and chain it
    if (arena->pos + bytes > arena->reserved) {
        Arena* next = ArenaAlloc(arena->reserved, arena->init_committed);
        next->prev = holder->current;
        holder->current = next->current;
        arena = next;
    }

    // Out of committed memory — commit more pages from OS
    if (arena->pos + bytes > arena->committed) {
        s64 pagesize = PlatformPageSize();
        s64 aligned_bytes = AlignPow2(arena->pos + bytes, pagesize) - arena->committed;
        PlatformVirtualCommit((u8*)arena->current + arena->committed, aligned_bytes);
        arena->committed += aligned_bytes;
    }

    u8* ptr = (u8*)arena->current + arena->pos;
    arena->pos += bytes;
    return (T*)ptr;
}

template <typename T>
static T*
ArenaPushAligned(Arena* holder, u64 n, s64 alignment) {
    holder->current->pos = AlignPow2(holder->current->pos, alignment);
    return ArenaPush<T>(holder, n);
}

template <typename T>
static void
ArenaPop(Arena* holder, u32 n = 1) {
    Arena* arena = holder->current;
    s64 bytes = (s64)(n * sizeof(T));
    assert(bytes + ARENA_HEADER_SIZE <= arena->pos);
    arena->pos -= bytes;
#ifndef NDEBUG
    u8* ptr = (u8*)arena + arena->pos;
    memset(ptr, 0, bytes);
#endif
}

static void
ArenaFree(Arena* arena) {
    for (Arena *c = arena->current, *p = nullptr; c != nullptr; c = p) {
        p = c->prev;
        PlatformVirtualFree(c->current, c->reserved);
    }
}

