// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <string.h>

#include <baremetal/isa.h>

// The command whose output proves each row. The stop is proved on the GPU: a
// stop written at each boundary ends the program there. Every other row is
// proved only by its length, which tiles every corpus body from each program's
// first byte to its stop.
#define STOP_CONFIRM                                                           \
    "bm gpu stop-walk tests/kernels/probe_two_stores.metal --at all"
#define UNK_CONFIRM "bm gpu coverage tests/corpus"
// The compiler has written no instruction of these rows. Each is an emitted
// one with bits changed, run once with room for each length: only the length
// the GPU reads keeps the program in step and lets the store run.
#define PATCH_CONFIRM "ctest --test-dir build -R isa_lengths"

// Every bit a catch-all row does not match belongs to one of its unk fields,
// so decoding then encoding any instruction gives back its bytes.
static const bm_isa_field unk_020000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_03000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_03000700000000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 61, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_04000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_09000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_090004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_090005000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_0900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_0b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_0b000600020000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 46, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_0b000700000000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 61, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_0c000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_0c00010000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 46, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_10000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_100004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1000040001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_10000400020000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 46, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_100005000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1000060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1100060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_120000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_13000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_13000700000000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 61, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_14000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_18000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_180004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_19000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_190004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1b000700000000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 61, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1c000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1c00010000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 46, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_1f010000000000000000_fields[] = {{"unk0", 9, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 73, 7, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_220000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_23000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_270000000000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 21, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_270100000000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 21, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_270200000000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 21, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_27030000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 5, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_27040000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 5, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_270500000000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 21, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_270600000000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 21, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_27070000000000000000_fields[] = {{"unk0", 11, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 75, 5, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_28000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_280004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_29000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_290004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_290005000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_2900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_2b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_2b000700000000000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 61, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_2c000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_320000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_39000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_390004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_3900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_3b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_420000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_49000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_490004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_4900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_4b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_520000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_59000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_590004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_5900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_5b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_620000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_6700000000000000000000000000_fields[] = {{"unk0", 8, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 72, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_69000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_690004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_6900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_6b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_720000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_79000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_790004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_7900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_7b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_820000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_89000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_890004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_890005000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_8900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_8b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_920000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_99000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_990004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_990005000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_9900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_9b000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_9f0000000000000000000000_fields[] = {{"unk0", 9, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 73, 23, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_9f010000000000000000_fields[] = {{"unk0", 9, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 73, 7, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_a20000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_a700000000000000_fields[] = {{"unk0", 8, 56, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_a9000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_a90004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_a900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_ab000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_b20000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_b9000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_b90004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_b900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_bb000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_bc000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 18, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_c20000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_c9000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_c90004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_c900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_cb000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_d20000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_d9000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_d90004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_d900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_db000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_e20000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_e700000000000000000000000000_fields[] = {{"unk0", 8, 64, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 72, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_e9000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_e90004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_e900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_eb000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_f20000000000_fields[] = {{"unk0", 8, 40, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_f9000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_f90004000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_f90005000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 14, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_f900060001000000_fields[] = {{"unk0", 8, 8, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk2", 34, 30, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field unk_fb000000_fields[] = {{"unk0", 8, 10, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 19, 13, BM_ISA_FIELD_UNKNOWN, NULL}};

// The named rows come first, so an instruction they cover never reaches the
// catch-all row of its length. Their fields were proved by patching them on the
// GPU; confirm lists the rows of tests/isa/g16-confirm.tsv that did it. Every
// bit outside a field is a match bit: these rows cover exactly the forms the
// listed kernels hold, and the catch-all rows take the rest.
static const bm_isa_field sr0_fields[] = {{"sel", 8, 8, BM_ISA_FIELD_SELECTOR, "sr-sel"}};
static const bm_isa_field sr161_fields[] = {{"sel", 8, 8, BM_ISA_FIELD_SELECTOR, "tid-sel"}};
static const bm_isa_field ld2_fields[] = {{"dst", 25, 6, BM_ISA_FIELD_REGISTER, "ld-dst"}, {"base", 32, 8, BM_ISA_FIELD_UNIFORM, "ld-base"}, {"idx", 40, 8, BM_ISA_FIELD_REGISTER, "ld-idx"}, {"wait", 72, 1, BM_ISA_FIELD_FLAG, "ld-wait"}, {"unk0", 12, 1, BM_ISA_FIELD_UNKNOWN, NULL}, {"unk1", 20, 1, BM_ISA_FIELD_UNKNOWN, NULL}};
static const bm_isa_field st3_fields[] = {{"src", 25, 6, BM_ISA_FIELD_REGISTER, "st-src"}, {"base", 32, 8, BM_ISA_FIELD_UNIFORM, "st-base"}};
static const bm_isa_field fadd4_fields[] = {{"neg1", 43, 1, BM_ISA_FIELD_FLAG, "fadd-neg1"}, {"s0", 9, 6, BM_ISA_FIELD_REGISTER, "fadd-s0"}, {"s1", 25, 6, BM_ISA_FIELD_REGISTER, "fadd-s1"}};
static const bm_isa_field fmul5_fields[] = {{"s0", 9, 6, BM_ISA_FIELD_REGISTER, "fmul-s0"}, {"s1", 25, 6, BM_ISA_FIELD_REGISTER, "fmul-s1"}};
static const bm_isa_field ffma6_fields[] = {{"neg0", 59, 1, BM_ISA_FIELD_FLAG, "ffma-neg0"}, {"s0", 9, 6, BM_ISA_FIELD_REGISTER, "ffma-s0,ffma-swap"}, {"s1", 25, 6, BM_ISA_FIELD_UNIFORM, "ffma-s1-u"}, {"s2", 41, 6, BM_ISA_FIELD_REGISTER, "ffma-s2,ffma-swap"}};
static const bm_isa_field ffma7_fields[] = {{"neg0", 59, 1, BM_ISA_FIELD_FLAG, "ffma-neg0"}, {"s0", 9, 6, BM_ISA_FIELD_REGISTER, "ffma-s0,ffma-swap"}, {"s1", 25, 6, BM_ISA_FIELD_FLOAT, "const-7p5,const-0p25"}, {"s2", 41, 6, BM_ISA_FIELD_REGISTER, "ffma-s2,ffma-swap"}};
static const bm_isa_field iadd8_fields[] = {{"imm", 41, 8, BM_ISA_FIELD_IMMEDIATE, "iadd-imm,iadd-imm200"}};

// Each row matches the whole first byte and the bits bm_isa_length reads for
// that byte, so every instruction a row matches has the row's length.
const bm_isa_encoding bm_isa_g16[] = {
    {"stop", 4, {0xff, 0xff, 0xff, 0xff}, {0x0e, 0x00, 0x00, 0x00}, NULL, 0,
     STOP_CONFIRM},
    {"sr", 4, {0xff, 0x00, 0xff, 0xff}, {0x1c, 0x00, 0x10, 0x06}, sr0_fields, 1, "sr-sel"},
    {"sr16", 4, {0xff, 0x00, 0xff, 0xff}, {0x04, 0x00, 0x10, 0x06}, sr161_fields, 1, "tid-sel"},
    {"ld", 14, {0xff, 0xef, 0xef, 0x81, 0x00, 0x00, 0xff, 0xff, 0xff, 0xfe, 0xff, 0xff, 0xff, 0xff}, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x20, 0x00, 0x51, 0x00, 0x00, 0x40, 0x46, 0x00}, ld2_fields, 6, "ld-base,ld-dst,ld-idx,ld-wait"},
    {"st", 14, {0xff, 0xff, 0xff, 0x81, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, {0xe7, 0x00, 0x54, 0x00, 0x00, 0x01, 0x21, 0x00, 0x11, 0x00, 0x00, 0x90, 0x11, 0x00}, st3_fields, 2, "st-base,st-src"},
    {"fadd", 6, {0xff, 0x81, 0xff, 0x81, 0xff, 0xf7}, {0x09, 0x01, 0x1c, 0x01, 0x00, 0xc0}, fadd4_fields, 3, "fadd-neg1,fadd-s0,fadd-s1"},
    {"fmul", 6, {0xff, 0x81, 0xff, 0x81, 0xff, 0xff}, {0x09, 0x01, 0x1d, 0x01, 0x00, 0xc0}, fmul5_fields, 2, "fmul-s0,fmul-s1"},
    {"ffma", 8, {0xff, 0x81, 0xff, 0x81, 0xff, 0x81, 0xff, 0xf7}, {0x09, 0x01, 0x0e, 0x01, 0x81, 0x00, 0x02, 0xc2}, ffma6_fields, 4, "ffma-neg0,ffma-s0,ffma-s1-u,ffma-s2,ffma-swap"},
    {"ffma", 8, {0xff, 0x81, 0xff, 0x81, 0xff, 0x81, 0xff, 0xf7}, {0x09, 0x01, 0x0e, 0x81, 0x81, 0x00, 0x02, 0xc2}, ffma7_fields, 4, "const-0p25,const-7p5,ffma-neg0,ffma-s0,ffma-s2,ffma-swap"},
    {"iadd", 10, {0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0xfe, 0xff, 0xff, 0xff}, {0x9f, 0x11, 0x54, 0x00, 0x02, 0x00, 0x08, 0x88, 0x11, 0x04}, iadd8_fields, 1, "iadd-imm,iadd-imm200"},
    {"unk_020000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x02, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_020000000000_fields, 1, UNK_CONFIRM},
    {"unk_03000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x03, 0x00, 0x00, 0x00}, unk_03000000_fields, 2, UNK_CONFIRM},
    {"unk_03000700000000000000", 10, {0xff, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x03, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_03000700000000000000_fields, 2, UNK_CONFIRM},
    {"unk_04000000", 4, {0xff, 0x00, 0x03, 0x00}, {0x04, 0x00, 0x00, 0x00}, unk_04000000_fields, 2, UNK_CONFIRM},
    {"unk_09000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x09, 0x00, 0x00, 0x00}, unk_09000000_fields, 2, UNK_CONFIRM},
    {"unk_090004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x09, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_090004000000_fields, 3, UNK_CONFIRM},
    {"unk_090005000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x09, 0x00, 0x05, 0x00, 0x00, 0x00}, unk_090005000000_fields, 3, UNK_CONFIRM},
    {"unk_0900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x09, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_0900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_0b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x0b, 0x00, 0x00, 0x00}, unk_0b000000_fields, 2, UNK_CONFIRM},
    {"unk_0b000600020000000000", 10, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x0b, 0x00, 0x06, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_0b000600020000000000_fields, 3, UNK_CONFIRM},
    {"unk_0b000700000000000000", 10, {0xff, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x0b, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_0b000700000000000000_fields, 2, UNK_CONFIRM},
    {"unk_0c000000", 4, {0xff, 0x00, 0x03, 0x00}, {0x0c, 0x00, 0x00, 0x00}, unk_0c000000_fields, 2, UNK_CONFIRM},
    {"unk_0c00010000000000", 8, {0xff, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_0c00010000000000_fields, 2, UNK_CONFIRM},
    {"unk_10000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x10, 0x00, 0x00, 0x00}, unk_10000000_fields, 2, UNK_CONFIRM},
    {"unk_100004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x10, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_100004000000_fields, 3, UNK_CONFIRM},
    {"unk_1000040001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x10, 0x00, 0x04, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_1000040001000000_fields, 3, UNK_CONFIRM},
    {"unk_10000400020000000000", 10, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x10, 0x00, 0x04, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_10000400020000000000_fields, 3, UNK_CONFIRM},
    {"unk_100005000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x10, 0x00, 0x05, 0x00, 0x00, 0x00}, unk_100005000000_fields, 3, UNK_CONFIRM},
    {"unk_1000060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x10, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_1000060001000000_fields, 3, UNK_CONFIRM},
    {"unk_1100060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x11, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_1100060001000000_fields, 3, UNK_CONFIRM},
    {"unk_120000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x12, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_120000000000_fields, 1, UNK_CONFIRM},
    {"unk_13000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x13, 0x00, 0x00, 0x00}, unk_13000000_fields, 2, UNK_CONFIRM},
    {"unk_13000700000000000000", 10, {0xff, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x13, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_13000700000000000000_fields, 2, UNK_CONFIRM},
    {"unk_14000000", 4, {0xff, 0x00, 0x03, 0x00}, {0x14, 0x00, 0x00, 0x00}, unk_14000000_fields, 2, UNK_CONFIRM},
    {"unk_18000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x18, 0x00, 0x00, 0x00}, unk_18000000_fields, 2, UNK_CONFIRM},
    {"unk_180004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x18, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_180004000000_fields, 3, UNK_CONFIRM},
    {"unk_19000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x19, 0x00, 0x00, 0x00}, unk_19000000_fields, 2, UNK_CONFIRM},
    {"unk_190004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x19, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_190004000000_fields, 3, UNK_CONFIRM},
    {"unk_1900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x19, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_1900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_1b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x1b, 0x00, 0x00, 0x00}, unk_1b000000_fields, 2, UNK_CONFIRM},
    {"unk_1b000700000000000000", 10, {0xff, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x1b, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_1b000700000000000000_fields, 2, UNK_CONFIRM},
    {"unk_1c000000", 4, {0xff, 0x00, 0x03, 0x00}, {0x1c, 0x00, 0x00, 0x00}, unk_1c000000_fields, 2, UNK_CONFIRM},
    {"unk_1c00010000000000", 8, {0xff, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x1c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_1c00010000000000_fields, 2, UNK_CONFIRM},
    {"unk_1f010000000000000000", 10, {0xff, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x1f, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_1f010000000000000000_fields, 2, UNK_CONFIRM},
    {"unk_220000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x22, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_220000000000_fields, 1, UNK_CONFIRM},
    {"unk_23000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x23, 0x00, 0x00, 0x00}, unk_23000000_fields, 2, UNK_CONFIRM},
    {"unk_270000000000000000000000", 12, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_270000000000000000000000_fields, 2, UNK_CONFIRM},
    {"unk_270100000000000000000000", 12, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_270100000000000000000000_fields, 2, PATCH_CONFIRM},
    {"unk_270200000000000000000000", 12, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_270200000000000000000000_fields, 2, PATCH_CONFIRM},
    {"unk_27030000000000000000", 10, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_27030000000000000000_fields, 2, PATCH_CONFIRM},
    {"unk_27040000000000000000", 10, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_27040000000000000000_fields, 2, PATCH_CONFIRM},
    {"unk_270500000000000000000000", 12, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_270500000000000000000000_fields, 2, PATCH_CONFIRM},
    {"unk_270600000000000000000000", 12, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_270600000000000000000000_fields, 2, PATCH_CONFIRM},
    {"unk_27070000000000000000", 10, {0xff, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x27, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_27070000000000000000_fields, 2, UNK_CONFIRM},
    {"unk_28000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x28, 0x00, 0x00, 0x00}, unk_28000000_fields, 2, UNK_CONFIRM},
    {"unk_280004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x28, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_280004000000_fields, 3, UNK_CONFIRM},
    {"unk_29000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x29, 0x00, 0x00, 0x00}, unk_29000000_fields, 2, UNK_CONFIRM},
    {"unk_290004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x29, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_290004000000_fields, 3, UNK_CONFIRM},
    {"unk_290005000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x29, 0x00, 0x05, 0x00, 0x00, 0x00}, unk_290005000000_fields, 3, UNK_CONFIRM},
    {"unk_2900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x29, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_2900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_2b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x2b, 0x00, 0x00, 0x00}, unk_2b000000_fields, 2, UNK_CONFIRM},
    {"unk_2b000700000000000000", 10, {0xff, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x2b, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_2b000700000000000000_fields, 2, UNK_CONFIRM},
    {"unk_2c000000", 4, {0xff, 0x00, 0x03, 0x00}, {0x2c, 0x00, 0x00, 0x00}, unk_2c000000_fields, 2, UNK_CONFIRM},
    {"unk_320000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x32, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_320000000000_fields, 1, UNK_CONFIRM},
    {"unk_39000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x39, 0x00, 0x00, 0x00}, unk_39000000_fields, 2, UNK_CONFIRM},
    {"unk_390004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x39, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_390004000000_fields, 3, UNK_CONFIRM},
    {"unk_3900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x39, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_3900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_3b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x3b, 0x00, 0x00, 0x00}, unk_3b000000_fields, 2, UNK_CONFIRM},
    {"unk_420000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x42, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_420000000000_fields, 1, UNK_CONFIRM},
    {"unk_49000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x49, 0x00, 0x00, 0x00}, unk_49000000_fields, 2, UNK_CONFIRM},
    {"unk_490004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x49, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_490004000000_fields, 3, UNK_CONFIRM},
    {"unk_4900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x49, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_4900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_4b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x4b, 0x00, 0x00, 0x00}, unk_4b000000_fields, 2, UNK_CONFIRM},
    {"unk_520000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x52, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_520000000000_fields, 1, UNK_CONFIRM},
    {"unk_59000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x59, 0x00, 0x00, 0x00}, unk_59000000_fields, 2, UNK_CONFIRM},
    {"unk_590004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x59, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_590004000000_fields, 3, UNK_CONFIRM},
    {"unk_5900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x59, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_5900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_5b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x5b, 0x00, 0x00, 0x00}, unk_5b000000_fields, 2, UNK_CONFIRM},
    {"unk_620000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x62, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_620000000000_fields, 1, UNK_CONFIRM},
    {"unk_6700000000000000000000000000", 14, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x67, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_6700000000000000000000000000_fields, 2, UNK_CONFIRM},
    {"unk_69000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x69, 0x00, 0x00, 0x00}, unk_69000000_fields, 2, UNK_CONFIRM},
    {"unk_690004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x69, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_690004000000_fields, 3, UNK_CONFIRM},
    {"unk_6900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x69, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_6900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_6b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x6b, 0x00, 0x00, 0x00}, unk_6b000000_fields, 2, UNK_CONFIRM},
    {"unk_720000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x72, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_720000000000_fields, 1, UNK_CONFIRM},
    {"unk_79000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x79, 0x00, 0x00, 0x00}, unk_79000000_fields, 2, UNK_CONFIRM},
    {"unk_790004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x79, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_790004000000_fields, 3, UNK_CONFIRM},
    {"unk_7900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x79, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_7900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_7b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x7b, 0x00, 0x00, 0x00}, unk_7b000000_fields, 2, UNK_CONFIRM},
    {"unk_820000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x82, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_820000000000_fields, 1, UNK_CONFIRM},
    {"unk_89000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x89, 0x00, 0x00, 0x00}, unk_89000000_fields, 2, UNK_CONFIRM},
    {"unk_890004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x89, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_890004000000_fields, 3, UNK_CONFIRM},
    {"unk_890005000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x89, 0x00, 0x05, 0x00, 0x00, 0x00}, unk_890005000000_fields, 3, UNK_CONFIRM},
    {"unk_8900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x89, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_8900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_8b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x8b, 0x00, 0x00, 0x00}, unk_8b000000_fields, 2, UNK_CONFIRM},
    {"unk_920000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x92, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_920000000000_fields, 1, UNK_CONFIRM},
    {"unk_99000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x99, 0x00, 0x00, 0x00}, unk_99000000_fields, 2, UNK_CONFIRM},
    {"unk_990004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x99, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_990004000000_fields, 3, UNK_CONFIRM},
    {"unk_990005000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0x99, 0x00, 0x05, 0x00, 0x00, 0x00}, unk_990005000000_fields, 3, UNK_CONFIRM},
    {"unk_9900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0x99, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_9900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_9b000000", 4, {0xff, 0x00, 0x04, 0x00}, {0x9b, 0x00, 0x00, 0x00}, unk_9b000000_fields, 2, UNK_CONFIRM},
    {"unk_9f0000000000000000000000", 12, {0xff, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x9f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_9f0000000000000000000000_fields, 2, UNK_CONFIRM},
    {"unk_9f010000000000000000", 10, {0xff, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0x9f, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_9f010000000000000000_fields, 2, UNK_CONFIRM},
    {"unk_a20000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xa2, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_a20000000000_fields, 1, UNK_CONFIRM},
    {"unk_a700000000000000", 8, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xa7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_a700000000000000_fields, 1, UNK_CONFIRM},
    {"unk_a9000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xa9, 0x00, 0x00, 0x00}, unk_a9000000_fields, 2, UNK_CONFIRM},
    {"unk_a90004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0xa9, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_a90004000000_fields, 3, UNK_CONFIRM},
    {"unk_a900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0xa9, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_a900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_ab000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xab, 0x00, 0x00, 0x00}, unk_ab000000_fields, 2, UNK_CONFIRM},
    {"unk_b20000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xb2, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_b20000000000_fields, 1, UNK_CONFIRM},
    {"unk_b9000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xb9, 0x00, 0x00, 0x00}, unk_b9000000_fields, 2, UNK_CONFIRM},
    {"unk_b90004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0xb9, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_b90004000000_fields, 3, UNK_CONFIRM},
    {"unk_b900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0xb9, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_b900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_bb000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xbb, 0x00, 0x00, 0x00}, unk_bb000000_fields, 2, UNK_CONFIRM},
    {"unk_bc000000", 4, {0xff, 0x00, 0x03, 0x00}, {0xbc, 0x00, 0x00, 0x00}, unk_bc000000_fields, 2, UNK_CONFIRM},
    {"unk_c20000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xc2, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_c20000000000_fields, 1, UNK_CONFIRM},
    {"unk_c9000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xc9, 0x00, 0x00, 0x00}, unk_c9000000_fields, 2, UNK_CONFIRM},
    {"unk_c90004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0xc9, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_c90004000000_fields, 3, UNK_CONFIRM},
    {"unk_c900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0xc9, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_c900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_cb000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xcb, 0x00, 0x00, 0x00}, unk_cb000000_fields, 2, UNK_CONFIRM},
    {"unk_d20000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xd2, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_d20000000000_fields, 1, UNK_CONFIRM},
    {"unk_d9000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xd9, 0x00, 0x00, 0x00}, unk_d9000000_fields, 2, UNK_CONFIRM},
    {"unk_d90004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0xd9, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_d90004000000_fields, 3, UNK_CONFIRM},
    {"unk_d900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0xd9, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_d900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_db000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xdb, 0x00, 0x00, 0x00}, unk_db000000_fields, 2, UNK_CONFIRM},
    {"unk_e20000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xe2, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_e20000000000_fields, 1, UNK_CONFIRM},
    {"unk_e700000000000000000000000000", 14, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xe7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_e700000000000000000000000000_fields, 2, UNK_CONFIRM},
    {"unk_e9000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xe9, 0x00, 0x00, 0x00}, unk_e9000000_fields, 2, UNK_CONFIRM},
    {"unk_e90004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0xe9, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_e90004000000_fields, 3, UNK_CONFIRM},
    {"unk_e900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0xe9, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_e900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_eb000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xeb, 0x00, 0x00, 0x00}, unk_eb000000_fields, 2, UNK_CONFIRM},
    {"unk_f20000000000", 6, {0xff, 0x00, 0x00, 0x00, 0x00, 0x00}, {0xf2, 0x00, 0x00, 0x00, 0x00, 0x00}, unk_f20000000000_fields, 1, UNK_CONFIRM},
    {"unk_f9000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xf9, 0x00, 0x00, 0x00}, unk_f9000000_fields, 2, UNK_CONFIRM},
    {"unk_f90004000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0xf9, 0x00, 0x04, 0x00, 0x00, 0x00}, unk_f90004000000_fields, 3, UNK_CONFIRM},
    {"unk_f90005000000", 6, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00}, {0xf9, 0x00, 0x05, 0x00, 0x00, 0x00}, unk_f90005000000_fields, 3, UNK_CONFIRM},
    {"unk_f900060001000000", 8, {0xff, 0x00, 0x07, 0x00, 0x03, 0x00, 0x00, 0x00}, {0xf9, 0x00, 0x06, 0x00, 0x01, 0x00, 0x00, 0x00}, unk_f900060001000000_fields, 3, UNK_CONFIRM},
    {"unk_fb000000", 4, {0xff, 0x00, 0x04, 0x00}, {0xfb, 0x00, 0x00, 0x00}, unk_fb000000_fields, 2, UNK_CONFIRM},
};

const size_t bm_isa_g16_count = sizeof bm_isa_g16 / sizeof bm_isa_g16[0];

const bm_isa_encoding *bm_isa_stop(void)
{
    return &bm_isa_g16[0];
}

// The length rule, read off the corpus and checked on this machine; see
// docs/isa/g16.md for the evidence and the rules it replaced. The first byte
// picks a form, and each form reads a few bits of the next four bytes, none of
// which holds a literal that any corpus row varies. Every read is bounded by
// available, and 0 means the bytes end before a bit the rule needs.
size_t bm_isa_length(const unsigned char *bytes, size_t available)
{
    if (bytes == NULL || available < 1) {
        return 0;
    }
    unsigned first = bytes[0];
    if ((first & 0x3f) == 0x27) {
        if (first & 0x40) {
            return 14;
        }
        if (first & 0x80) {
            return 8;
        }
        if (available < 2) {
            return 0;
        }
        unsigned form = bytes[1] & 0x07;
        return form == 3 || form == 4 || form == 7 ? 10 : 12;
    }
    if ((first & 0x0f) == 0x02) {
        return 6;
    }
    if (available < 2) {
        return 0;
    }
    if (first == 0x0e && bytes[1] == 0x00) {
        return 4;
    }
    if ((first & 0x0f) == 0x0f) {
        return (bytes[1] & 0x01) ? 10 : 12;
    }
    if (available < 3) {
        return 0;
    }
    if ((first & 0x07) == 0x04) {
        return (bytes[2] & 0x03) ? 8 : 4;
    }
    if (!(bytes[2] & 0x04)) {
        return 4;
    }
    if ((bytes[2] & 0x03) == 0x03) {
        return 10;
    }
    if (available < 5) {
        return 0;
    }
    return 6 + 2 * (size_t)(bytes[4] & 0x03);
}

static bm_status write_bytes(FILE *out, const uint8_t *bytes, size_t length)
{
    for (size_t b = 0; b < length; b++) {
        if (fprintf(out, b == 0 ? "%02x" : " %02x", bytes[b]) < 0) {
            return BM_ERR_WRITE;
        }
    }
    return BM_OK;
}

bm_status bm_isa_write_rows(FILE *out)
{
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        if (fprintf(out, "%-10s len=%-2u mask=", row->mnemonic, row->length) <
                0 ||
            write_bytes(out, row->match_mask, row->length) != BM_OK ||
            fputs(" bits=", out) < 0 ||
            write_bytes(out, row->match_bits, row->length) != BM_OK ||
            fprintf(out, " confirm=%s\n", row->confirm) < 0) {
            return BM_ERR_WRITE;
        }
    }
    return BM_OK;
}

bm_status bm_isa_write_markdown(FILE *out)
{
    if (fputs("| mnemonic | length | match mask | match bits | confirm |\n"
              "| --- | --- | --- | --- | --- |\n",
              out) < 0) {
        return BM_ERR_WRITE;
    }
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        if (fprintf(out, "| `%s` | %u | `", row->mnemonic, row->length) < 0 ||
            write_bytes(out, row->match_mask, row->length) != BM_OK ||
            fputs("` | `", out) < 0 ||
            write_bytes(out, row->match_bits, row->length) != BM_OK ||
            fprintf(out, "` | `%s` |\n", row->confirm) < 0) {
            return BM_ERR_WRITE;
        }
    }
    return BM_OK;
}
