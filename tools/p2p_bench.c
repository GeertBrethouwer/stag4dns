/*
 * p2p_bench -- exchange bandwidth between the GPUs of one node, as in the slab transposes of stag4dns:
 * an all-to-all in which every rank sends one block of its buffer to each other rank.
 *
 *   mpicc -O2 -cuda -cudalib=nccl tools/p2p_bench.c -o p2p_bench
 *   srun --mpi=pmix ./p2p_bench [MB per rank ...]        (one rank per GPU; default 2016 504 126 MB)
 *
 * Methods, each timed between two MPI barriers (best and mean of NREP repetitions after a warm-up):
 *   nccl      NCCL grouped send/receive, as s4_nccl_alltoall (src/s4_nccl.c) in the transposes
 *   ce_1s     direct copies into the receive buffers of the other GPUs (CUDA IPC handles,
 *             cudaMemcpyAsync device to device = copy engines), one stream, peers one after the other
 *   ce_ps     the same with one stream per peer (copies to all peers at the same time)
 *   local     cudaMemcpyAsync of the whole buffer within the GPU (reference: memory bandwidth of a copy)
 * GB/s per GPU = bytes sent to the other ranks / time (the same amount is received at the same time).
 * Every method is checked: block p of the send buffer of rank r is filled with the byte (16 r + p) and
 * must arrive as block r of the receive buffer of rank p.
 *
 * The CUDA runtime and NCCL functions are declared here (no include paths needed), as in src/s4_nccl.c.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *cudaStream_t;
typedef struct { char reserved[64]; } cudaIpcMemHandle_t;
extern int cudaSetDevice(int);
extern int cudaGetDeviceCount(int *);
extern int cudaMalloc(void **, size_t);
extern int cudaFree(void *);
extern int cudaMemset(void *, int, size_t);
extern int cudaMemcpy(void *, const void *, size_t, int);
extern int cudaMemcpyAsync(void *, const void *, size_t, int, cudaStream_t);
extern int cudaStreamCreate(cudaStream_t *);
extern int cudaStreamSynchronize(cudaStream_t);
extern int cudaDeviceSynchronize(void);
extern int cudaIpcGetMemHandle(cudaIpcMemHandle_t *, void *);
extern int cudaIpcOpenMemHandle(void **, cudaIpcMemHandle_t, unsigned int);
extern int cudaIpcCloseMemHandle(void *);
extern const char *cudaGetErrorString(int);
enum { cpyD2H = 2, cpyD2D = 3, ipcLazy = 1 };

typedef struct { char internal[128]; } ncclUniqueId;
typedef struct ncclComm *ncclComm_t;
extern int ncclGetUniqueId(ncclUniqueId *);
extern int ncclCommInitRank(ncclComm_t *, int, ncclUniqueId, int);
extern int ncclCommDestroy(ncclComm_t);
extern int ncclGroupStart(void);
extern int ncclGroupEnd(void);
extern int ncclSend(const void *, size_t, int, int, ncclComm_t, cudaStream_t);
extern int ncclRecv(void *, size_t, int, int, ncclComm_t, cudaStream_t);
extern const char *ncclGetErrorString(int);
enum { ncclFloat64 = 8 };

#define NREP 10
#define MAXR 64
static int rank, nranks;

static void ck(int e, const char *what) {
  if (e) { fprintf(stderr, "rank %d: %s: CUDA error %d (%s)\n", rank, what, e, cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); }
}
static void ckn(int e, const char *what) {
  if (e) { fprintf(stderr, "rank %d: %s: NCCL error %d (%s)\n", rank, what, e, ncclGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); }
}

/* block p of the send buffer: byte 16*rank+p; the receive buffer: 0xff */
static void fill(char *s, char *r, size_t blk) {
  for (int p = 0; p < nranks; ++p) ck(cudaMemset(s + p * blk, (16 * rank + p) & 0xff, blk), "memset");
  ck(cudaMemset(r, 0xff, blk * nranks), "memset");
  ck(cudaDeviceSynchronize(), "sync");
}

/* block q of the receive buffer must hold the byte 16*q+rank (first, middle and last byte of each block;
   the own block is not checked for the copy methods, which do not move it) */
static int check(const char *r, size_t blk, int own) {
  int bad = 0;
  for (int q = 0; q < nranks; ++q) {
    if (q == rank && !own) continue;
    size_t off[3] = {0, blk / 2, blk - 1};
    for (int m = 0; m < 3; ++m) {
      unsigned char c;
      ck(cudaMemcpy(&c, r + q * blk + off[m], 1, cpyD2H), "check copy");
      if (c != ((16 * q + rank) & 0xff)) bad = 1;
    }
  }
  int gbad;
  MPI_Allreduce(&bad, &gbad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return gbad;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  if (nranks > MAXR) { if (!rank) fprintf(stderr, "at most %d ranks\n", MAXR); MPI_Abort(MPI_COMM_WORLD, 1); }
  MPI_Comm node;
  int lrank, lsize, ndev;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &lrank);
  MPI_Comm_size(node, &lsize);
  ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
  ck(cudaSetDevice(lrank % ndev), "cudaSetDevice");
  int ipc_ok = (lsize == nranks);   /* direct copies only within one node */

  double mbs[16];
  int nsz = 0;
  for (int i = 1; i < argc && nsz < 16; ++i) mbs[nsz++] = atof(argv[i]);
  if (nsz == 0) { mbs[0] = 2016; mbs[1] = 504; mbs[2] = 126; nsz = 3; }

  ncclUniqueId id;
  if (!rank) ckn(ncclGetUniqueId(&id), "ncclGetUniqueId");
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  ckn(ncclCommInitRank(&comm, nranks, id, rank), "ncclCommInitRank");
  cudaStream_t st[MAXR];
  for (int p = 0; p < nranks; ++p) ck(cudaStreamCreate(&st[p]), "cudaStreamCreate");

  if (!rank) {
    printf("p2p_bench: %d ranks, %d GPU(s) per node seen by each rank, %s\n", nranks, ndev,
           ipc_ok ? "all ranks on one node (direct copies tested)" : "several nodes (direct copies skipped)");
    printf("%-8s %10s %10s %10s %10s %10s  %s\n", "method", "MB/rank", "MB sent", "best ms", "mean ms", "GB/s", "check");
  }
  for (int iz = 0; iz < nsz; ++iz) {
    size_t blk = (size_t)(mbs[iz] * 1048576.0 / nranks);
    blk = (blk + 255) / 256 * 256;
    size_t tot = blk * nranks;
    char *s, *r;
    ck(cudaMalloc((void **)&s, tot), "cudaMalloc");
    ck(cudaMalloc((void **)&r, tot), "cudaMalloc");
    /* IPC handles of the receive buffers of all ranks */
    char *peer[MAXR] = {0};
    if (ipc_ok) {
      cudaIpcMemHandle_t h, hall[MAXR];
      ck(cudaIpcGetMemHandle(&h, r), "cudaIpcGetMemHandle");
      MPI_Allgather(&h, sizeof(h), MPI_BYTE, hall, sizeof(h), MPI_BYTE, MPI_COMM_WORLD);
      for (int p = 0; p < nranks; ++p)
        if (p != rank) ck(cudaIpcOpenMemHandle((void **)&peer[p], hall[p], ipcLazy), "cudaIpcOpenMemHandle");
    }
    for (int m = 0; m < 4; ++m) {
      const char *name[4] = {"nccl", "ce_1s", "ce_ps", "local"};
      if ((m == 1 || m == 2) && !ipc_ok) continue;
      fill(s, r, blk);
      double best = 1e30, sum = 0;
      int bad = 0;
      for (int it = 0; it <= NREP; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        if (m == 0) {
          ckn(ncclGroupStart(), "ncclGroupStart");
          for (int p = 0; p < nranks; ++p) {
            ckn(ncclSend(s + p * blk, blk / 8, ncclFloat64, p, comm, st[0]), "ncclSend");
            ckn(ncclRecv(r + p * blk, blk / 8, ncclFloat64, p, comm, st[0]), "ncclRecv");
          }
          ckn(ncclGroupEnd(), "ncclGroupEnd");
          ck(cudaStreamSynchronize(st[0]), "sync");
        } else if (m == 1 || m == 2) {
          /* rank r writes its block p into block r of the receive buffer of rank p; start with the next
             rank so that not all ranks write to the same GPU at the same time */
          for (int q = 1; q < nranks; ++q) {
            int p = (rank + q) % nranks;
            ck(cudaMemcpyAsync(peer[p] + rank * blk, s + p * blk, blk, cpyD2D, m == 1 ? st[0] : st[p]), "copy");
          }
          for (int p = 0; p < nranks; ++p) ck(cudaStreamSynchronize(st[p]), "sync");
        } else {
          ck(cudaMemcpyAsync(r, s, tot, cpyD2D, st[0]), "copy");
          ck(cudaStreamSynchronize(st[0]), "sync");
        }
        MPI_Barrier(MPI_COMM_WORLD);   /* the copies into this rank's buffer are complete on all ranks */
        double t = MPI_Wtime() - t0;
        if (it > 0) { sum += t; if (t < best) best = t; }
        if (it == 0) {
          if (m == 3) {
            /* local copy: receive buffer = send buffer, check block p = byte 16*rank+p */
            for (int p = 0; p < nranks && !bad; ++p) {
              unsigned char c;
              ck(cudaMemcpy(&c, r + p * blk + blk - 1, 1, cpyD2H), "check copy");
              bad = (c != ((16 * rank + p) & 0xff));
            }
            int gbad; MPI_Allreduce(&bad, &gbad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD); bad = gbad;
          } else {
            bad = check(r, blk, m == 0);
          }
        }
      }
      double sent = (m == 3) ? (double)tot : (double)blk * (nranks - 1);
      if (!rank)
        printf("%-8s %10.1f %10.1f %10.3f %10.3f %10.1f  %s\n", name[m], tot / 1048576.0, sent / 1048576.0,
               best * 1e3, sum / NREP * 1e3, sent / best / 1e9, bad ? "WRONG" : "ok");
    }
    for (int p = 0; p < nranks; ++p)
      if (peer[p]) ck(cudaIpcCloseMemHandle(peer[p]), "cudaIpcCloseMemHandle");
    MPI_Barrier(MPI_COMM_WORLD);
    ck(cudaFree(s), "cudaFree");
    ck(cudaFree(r), "cudaFree");
  }
  if (!rank)
    printf("(GB/s per GPU: bytes sent to the other GPUs / best time; local: bytes copied within the GPU / best time)\n");
  ncclCommDestroy(comm);
  MPI_Finalize();
  return 0;
}
