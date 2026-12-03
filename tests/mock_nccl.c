/*
 * Mock of the NCCL (and two CUDA runtime) functions used by src/s4_nccl.c, implemented with MPI on host memory.
 * Only for testing the NCCL code path of stag4dns on a CPU (make ACC=1 NCCL_MOCK=1): with gfortran -fopenacc the
 * "device" addresses are host addresses.
 *   ncclGetUniqueId   -> an id unique to the calling rank and call
 *   ncclCommInitRank  -> MPI_Comm_split of MPI_COMM_WORLD by the id (collective over all ranks, as stag4dns
 *                        creates its communicators in the same order on every rank)
 *   ncclGroupStart/End, ncclSend/Recv -> MPI_Isend/Irecv posted at ncclGroupEnd, then MPI_Waitall
 */
#include <mpi.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char internal[128]; } ncclUniqueId;
typedef struct ncclComm { MPI_Comm comm; int size; } *ncclComm_t;

static int ncalls = 0;
typedef struct { int send; void *buf; size_t count; int peer; MPI_Comm comm; } op_t;
static op_t ops[4096];
static int nops = 0, ingroup = 0;

int ncclGetUniqueId(ncclUniqueId *u) {
  int r;
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
  memset(u->internal, 0, 128);
  int color = r * 64 + (ncalls++);
  memcpy(u->internal, &color, sizeof(int));
  return 0;
}

int ncclCommInitRank(ncclComm_t *comm, int nranks, ncclUniqueId id, int rank) {
  int color;
  memcpy(&color, id.internal, sizeof(int));
  ncclComm_t c = (ncclComm_t)malloc(sizeof(*c));
  MPI_Comm_split(MPI_COMM_WORLD, color, rank, &c->comm);
  MPI_Comm_size(c->comm, &c->size);
  int r;
  MPI_Comm_rank(c->comm, &r);
  if (c->size != nranks || r != rank) return 3;   /* ncclInternalError */
  *comm = c;
  return 0;
}

int ncclCommDestroy(ncclComm_t c) {
  MPI_Comm_free(&c->comm);
  free(c);
  return 0;
}

int ncclGroupStart(void) { ingroup = 1; nops = 0; return 0; }

static int post(int send, void *buf, size_t count, int datatype, int peer, ncclComm_t c) {
  if (datatype != 8 || nops >= 4096) return 4;      /* ncclInvalidArgument */
  ops[nops++] = (op_t){send, buf, count, peer, c->comm};
  return 0;
}

int ncclSend(const void *buf, size_t count, int datatype, int peer, ncclComm_t c, void *stream) {
  (void)stream;
  return post(1, (void *)buf, count, datatype, peer, c);
}

int ncclRecv(void *buf, size_t count, int datatype, int peer, ncclComm_t c, void *stream) {
  (void)stream;
  return post(0, buf, count, datatype, peer, c);
}

int ncclGroupEnd(void) {
  MPI_Request *req = (MPI_Request *)malloc(sizeof(MPI_Request) * (nops ? nops : 1));
  for (int k = 0; k < nops; ++k) {   /* receives first, then sends */
    if (!ops[k].send) MPI_Irecv(ops[k].buf, (int)ops[k].count, MPI_DOUBLE, ops[k].peer, 77, ops[k].comm, &req[k]);
  }
  for (int k = 0; k < nops; ++k) {
    if (ops[k].send) MPI_Isend(ops[k].buf, (int)ops[k].count, MPI_DOUBLE, ops[k].peer, 77, ops[k].comm, &req[k]);
  }
  MPI_Waitall(nops, req, MPI_STATUSES_IGNORE);
  free(req);
  ingroup = 0; nops = 0;
  return 0;
}

const char *ncclGetErrorString(int r) { return r ? "mock NCCL error" : "no error"; }
int cudaStreamSynchronize(void *s) { (void)s; return 0; }
int cudaSetDevice(int d) { (void)d; return 0; }
