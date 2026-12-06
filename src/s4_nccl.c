/*
 * stag4dns -- thin C wrappers around NCCL for the transposes (grouped all-to-all) and the halo exchanges
 * (send/receive) on GPU buffers, called from mod_decomp (Fortran, bind(C)).
 *
 * The NCCL functions used here (ncclGetUniqueId, ncclCommInitRank, ncclGroupStart/End, ncclSend/Recv,
 * ncclCommDestroy, ncclGetErrorString; NCCL >= 2.7) are declared below instead of including nccl.h, so that no
 * include path is needed: the library comes with the NVIDIA HPC SDK (link with -cudalib=nccl).
 * All operations are enqueued on the given CUDA stream (the synchronous OpenACC queue of stag4dns) and the
 * stream is synchronised before returning, except in s4_nccl_alltoall_s (chunks of the pipelined transposes).
 */
#include <stddef.h>
#include <string.h>

typedef struct { char internal[128]; } ncclUniqueId;
typedef struct ncclComm *ncclComm_t;
typedef void *cudaStream_t;
typedef int ncclResult_t;
typedef int ncclDataType_t;
enum { s4_ncclFloat64 = 8 };          /* ncclDouble / ncclFloat64 in nccl.h */

extern ncclResult_t ncclGetUniqueId(ncclUniqueId *uniqueId);
extern ncclResult_t ncclCommInitRank(ncclComm_t *comm, int nranks, ncclUniqueId commId, int rank);
extern ncclResult_t ncclCommDestroy(ncclComm_t comm);
extern ncclResult_t ncclGroupStart(void);
extern ncclResult_t ncclGroupEnd(void);
extern ncclResult_t ncclSend(const void *sendbuff, size_t count, ncclDataType_t datatype, int peer,
                             ncclComm_t comm, cudaStream_t stream);
extern ncclResult_t ncclRecv(void *recvbuff, size_t count, ncclDataType_t datatype, int peer,
                             ncclComm_t comm, cudaStream_t stream);
extern const char *ncclGetErrorString(ncclResult_t result);
extern int cudaStreamSynchronize(cudaStream_t stream);
extern int cudaSetDevice(int device);

int s4_set_device(int dev) { return cudaSetDevice(dev); }

/* a new unique id (128 bytes, to be broadcast with MPI) */
int s4_nccl_unique_id(char *id) {
  ncclUniqueId u;
  int r = ncclGetUniqueId(&u);
  memcpy(id, u.internal, sizeof(u.internal));
  return r;
}

int s4_nccl_init(void **comm, int nranks, const char *id, int rank) {
  ncclUniqueId u;
  memcpy(u.internal, id, sizeof(u.internal));
  ncclComm_t c = NULL;
  int r = ncclCommInitRank(&c, nranks, u, rank);
  *comm = (void *)c;
  return r;
}

int s4_nccl_destroy(void *comm) { return ncclCommDestroy((ncclComm_t)comm); }

/* all-to-all with blocks of blk doubles: block p of s goes to rank p, block p of r comes from rank p */
int s4_nccl_alltoall(const double *s, double *r, long long blk, int nranks, void *comm, void *stream) {
  int e = ncclGroupStart();
  for (int p = 0; p < nranks && !e; ++p) {
    e = ncclSend(s + (size_t)p * blk, (size_t)blk, s4_ncclFloat64, p, (ncclComm_t)comm, (cudaStream_t)stream);
    if (!e) e = ncclRecv(r + (size_t)p * blk, (size_t)blk, s4_ncclFloat64, p, (ncclComm_t)comm, (cudaStream_t)stream);
  }
  int e2 = ncclGroupEnd();
  if (!e) e = e2;
  if (!e) e = cudaStreamSynchronize((cudaStream_t)stream) ? -1 : 0;
  return e;
}

/* one chunk of a pipelined all-to-all: cnt doubles at s + p*stride go to rank p, cnt doubles from rank p go
 * to r + p*stride.  Only enqueued on the stream (no synchronisation): the caller orders the next steps on the
 * GPU (OpenACC wait ... async) and waits at the end. */
int s4_nccl_alltoall_s(const double *s, double *r, long long cnt, long long stride, int nranks, void *comm,
                       void *stream) {
  int e = ncclGroupStart();
  for (int p = 0; p < nranks && !e; ++p) {
    e = ncclSend(s + (size_t)p * stride, (size_t)cnt, s4_ncclFloat64, p, (ncclComm_t)comm, (cudaStream_t)stream);
    if (!e) e = ncclRecv(r + (size_t)p * stride, (size_t)cnt, s4_ncclFloat64, p, (ncclComm_t)comm,
                         (cudaStream_t)stream);
  }
  int e2 = ncclGroupEnd();
  if (!e) e = e2;
  return e;
}

/* send n doubles to dest and receive n doubles from src */
int s4_nccl_sendrecv(const double *s, long long n, int dest, double *r, int src, void *comm, void *stream) {
  int e = ncclGroupStart();
  if (!e) e = ncclSend(s, (size_t)n, s4_ncclFloat64, dest, (ncclComm_t)comm, (cudaStream_t)stream);
  if (!e) e = ncclRecv(r, (size_t)n, s4_ncclFloat64, src, (ncclComm_t)comm, (cudaStream_t)stream);
  int e2 = ncclGroupEnd();
  if (!e) e = e2;
  if (!e) e = cudaStreamSynchronize((cudaStream_t)stream) ? -1 : 0;
  return e;
}

/* both directions at once (halo exchange): sa (n) -> dp, sb (n) -> dm; ra (n) <- dm, rb (n) <- dp.
 * Messages to the same peer are matched in the order they are posted (also when dp == dm). */
int s4_nccl_sendrecv2(const double *sa, const double *sb, long long n, int dp, int dm, double *ra, double *rb,
                      void *comm, void *stream) {
  int e = ncclGroupStart();
  if (!e) e = ncclSend(sa, (size_t)n, s4_ncclFloat64, dp, (ncclComm_t)comm, (cudaStream_t)stream);
  if (!e) e = ncclSend(sb, (size_t)n, s4_ncclFloat64, dm, (ncclComm_t)comm, (cudaStream_t)stream);
  if (!e) e = ncclRecv(ra, (size_t)n, s4_ncclFloat64, dm, (ncclComm_t)comm, (cudaStream_t)stream);
  if (!e) e = ncclRecv(rb, (size_t)n, s4_ncclFloat64, dp, (ncclComm_t)comm, (cudaStream_t)stream);
  int e2 = ncclGroupEnd();
  if (!e) e = e2;
  if (!e) e = cudaStreamSynchronize((cudaStream_t)stream) ? -1 : 0;
  return e;
}

/* error text (-1: CUDA error in cudaStreamSynchronize) */
void s4_nccl_errstr(int code, char *buf, int len) {
  const char *m = code == -1 ? "CUDA error (cudaStreamSynchronize)" : ncclGetErrorString(code);
  strncpy(buf, m ? m : "unknown NCCL error", (size_t)len);
  if (len > 0) buf[len - 1] = '\0';
}
