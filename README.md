# Learned Index for RocksDB

This repository contains a greenfield implementation of the learned index
architecture described in `PRD_Learned_Index_RocksDB.md`. The codebase provides
SST-level, level-level, and global-level learned index managers, configuration
options, compaction-aware updates, and lightweight integration hooks that mimic
how RocksDB would consume prediction hints.

## Project Layout

- `include/learned_index/`: Public headers for options, data structures, SST,
  level, and global managers, compaction hooks, and integration helpers.
- `src/`: Implementations for all managers plus serialization logic.
- `tests/learned_index_tests.cc`: Unit and integration tests covering the major
  components and the query-planning flow.

## Building

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

## Testing

```bash
ctest --test-dir build --output-on-failure
```

## Design Highlights

- **LSMLearnedIndexOptions** mirrors the PRD, enabling fine-grained control per
  LSM level and providing validation helpers.
- **SSTLearnedIndexManager** embeds learned index metadata into SST-owned models
  and performs compaction-aware incremental updates.
- **LevelLearnedIndexManager** maintains per-level statistics and prediction
  routing, ensuring overlapping Level-0 files are handled gracefully.
- **GlobalLearnedIndexManager** coordinates predictions across all levels and
  produces query plans consumable by the RocksDB integration layer.
- **Prediction APIs** surface block-level hints (level, SST file, block index,
  confidence scores) that a RocksDB query planner can use before falling back to
  traditional block indexes.
