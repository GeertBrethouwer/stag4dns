!-----------------------------------------------------------------------
! stag4dns -- 2D pencil decomposition, halo exchange and transposes
!
! Physical space lives in "y-pencils": every rank owns ALL wall-normal
! points and a block of (nx/p1) x (nz/p2) points in x and z.  Hence wall
! boundary closures and the banded Poisson solve in y are fully local.
!
!   y-pencil : (nxl, ny , nzl)   nxl = nx/p1, nzl = nz/p2
!   x-pencil : (nx , nyx, nzl)   nyx = ny/p1   (transpose inside comm_x)
!   z-pencil : (nz, nxl, nyz)    nyz = ny/p2   (transpose inside comm_z; z fastest,
!                                for contiguous z-FFTs)
!   s-pencil : (nz, nxs, ny)     complex, only with p1 = 1 ("slab" Poisson solver): all of z
!                                AND all of y, the nhx complex x-modes (nx/2+1, padded to a
!                                multiple of p2) split over comm_z, nxs = nhx/p2 per rank.
!                                The y-pencil then holds all of x, so the x-FFT works on
!                                it directly and one all-to-all each way suffices.
!
! All buffers are device resident.  The transposes (all-to-all inside comm_x /
! comm_z) and halo exchanges (send/receive) between ranks use NCCL in the GPU
! build (transpose_lib = 'auto' or 'nccl': NVLink inside a node, the site's
! network plugin between nodes, as cuDecomp/NCCL in HiCHAN), or GPU-aware MPI
! on device addresses (transpose_lib = 'mpi'; always in the CPU build).  With
! p1 = 1 (or p2 = 1) the corresponding transposes and halo exchanges are local
! device copies.
!-----------------------------------------------------------------------
module mod_decomp
  use mpi
  use, intrinsic :: iso_c_binding
  use mod_types
  use mod_param, only: transpose_lib, tr_chunks
  use mod_timer, only: tic, toc
#ifdef _OPENACC
  use openacc
#endif
  implicit none
  private
  public :: myid, nproc, comm_cart, comm_x, comm_z, p1, p2, coord, &
            nx, ny, nz, nxl, nzl, nyx, nyz, ioff, koff, jlo, jhi, &
            decomp_init, decomp_finalize, halo_xz, halo_xz2, halo_xz3, halo_xzn, halo_bufs, &
            transpose_y_to_x, transpose_x_to_y, transpose_y_to_z, transpose_z_to_y, &
            slab, nxs, xoffs, nhx, transpose_y_to_s, transpose_s_to_y, abort_run
  integer :: myid, nproc, comm_cart, comm_x, comm_z
  integer :: p1, p2, coord(2)
  integer :: nbr_xm, nbr_xp, nbr_zm, nbr_zp
  integer :: nx, ny, nz, nxl, nzl, nyx, nyz, ioff, koff, jlo, jhi
  ! slab Poisson solver (p1 = 1): complex s-pencil (nz, nxs, ny), complex x-modes xoffs+1..xoffs+nxs
  ! (mode m = 0..nx/2 has index m+1; indices nx/2+2..nhx are padding, zero in the s-pencil and
  ! not stored in the y-pencil, whose rows keep the length nx/2+1: cuFFT then uses its faster
  ! x-transform kernels)
  ! nhx: number of complex x-modes, nx/2+1 padded to a multiple of p2 (slab)
  logical :: slab = .false.
  integer :: nxs = 0, xoffs = 0, nhx = 0
  real(rp), allocatable, target :: hbuf_s(:), hbuf_r(:), tbuf_s(:), tbuf_r(:)
  ! NCCL
  logical :: use_nccl = .false.
  type(c_ptr) :: nc_cart = c_null_ptr, nc_x = c_null_ptr, nc_z = c_null_ptr
  integer(c_intptr_t) :: nstream = 0
  ! pipelined slab transposes: NCCL on OpenACC queue q_comm, unpacking on q_unp (packing: synchronous queue)
  integer, parameter :: q_comm = 2, q_unp = 3
  integer(c_intptr_t) :: nstream_c = 0
#ifdef _NCCL
  interface
    integer(c_int) function s4_set_device(dev) bind(C, name='s4_set_device')
      import :: c_int
      integer(c_int), value :: dev
    end function
    integer(c_int) function s4_nccl_unique_id(id) bind(C, name='s4_nccl_unique_id')
      import :: c_int, c_char
      character(kind=c_char) :: id(128)
    end function
    integer(c_int) function s4_nccl_init(comm, nranks, id, rank) bind(C, name='s4_nccl_init')
      import :: c_int, c_char, c_ptr
      type(c_ptr) :: comm
      integer(c_int), value :: nranks, rank
      character(kind=c_char) :: id(128)
    end function
    integer(c_int) function s4_nccl_destroy(comm) bind(C, name='s4_nccl_destroy')
      import :: c_int, c_ptr
      type(c_ptr), value :: comm
    end function
    integer(c_int) function s4_nccl_alltoall(sb, rb, blk, nranks, comm, stream) bind(C, name='s4_nccl_alltoall')
      import :: c_int, c_ptr, c_long_long, c_intptr_t
      type(c_ptr), value :: sb, rb, comm
      integer(c_long_long), value :: blk
      integer(c_int), value :: nranks
      integer(c_intptr_t), value :: stream
    end function
    integer(c_int) function s4_nccl_sendrecv(sb, n, dest, rb, src, comm, stream) bind(C, name='s4_nccl_sendrecv')
      import :: c_int, c_ptr, c_long_long, c_intptr_t
      type(c_ptr), value :: sb, rb, comm
      integer(c_long_long), value :: n
      integer(c_int), value :: dest, src
      integer(c_intptr_t), value :: stream
    end function
    integer(c_int) function s4_nccl_sendrecv2(sa, sb, n, dp, dm, ra, rb, comm, stream) &
        bind(C, name='s4_nccl_sendrecv2')
      import :: c_int, c_ptr, c_long_long, c_intptr_t
      type(c_ptr), value :: sa, sb, ra, rb, comm
      integer(c_long_long), value :: n
      integer(c_int), value :: dp, dm
      integer(c_intptr_t), value :: stream
    end function
    integer(c_int) function s4_nccl_alltoall_s(sb, rb, cnt, stride, nranks, comm, stream) &
        bind(C, name='s4_nccl_alltoall_s')
      import :: c_int, c_ptr, c_long_long, c_intptr_t
      type(c_ptr), value :: sb, rb, comm
      integer(c_long_long), value :: cnt, stride
      integer(c_int), value :: nranks
      integer(c_intptr_t), value :: stream
    end function
    subroutine s4_nccl_errstr(code, buf, len) bind(C, name='s4_nccl_errstr')
      import :: c_int, c_char
      integer(c_int), value :: code, len
      character(kind=c_char) :: buf(*)
    end subroutine
  end interface
#endif
contains
  !
  subroutine abort_run(msg)
    character(len=*), intent(in) :: msg
    integer :: ierr
    write(*,'(a)') 'stag4dns ERROR: '//trim(msg)
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr)
  end subroutine abort_run
  !
  subroutine decomp_init(nx_, ny_, nz_, p1in, p2in)
    integer, intent(in) :: nx_, ny_, nz_, p1in, p2in
    integer :: ierr, dims(2), nyt, nh, nt
    logical :: periods(2), remain(2)
    call MPI_Comm_rank(MPI_COMM_WORLD, myid, ierr)
    call MPI_Comm_size(MPI_COMM_WORLD, nproc, ierr)
    call select_device()
    nx = nx_; ny = ny_; nz = nz_
    if (p1in > 0 .and. p2in > 0) then
      dims = [p1in, p2in]
    else if (mod(nz, nproc) == 0 .and. mod(ny, nproc) == 0 .and. nz/nproc >= ng) then
      dims = [1, nproc]                       ! slab: x-transposes become local copies
    else
      dims = 0
      call MPI_Dims_create(nproc, 2, dims, ierr)
    end if
    if (dims(1)*dims(2) /= nproc) call abort_run('p1*p2 must equal the number of MPI ranks')
    p1 = dims(1); p2 = dims(2)
    if (mod(nx,2) /= 0 .or. mod(nz,2) /= 0) call abort_run('nx and nz must be even')
    if (mod(nx,p1) /= 0 .or. mod(ny,p1) /= 0) call abort_run('nx and ny must be divisible by p1')
    if (mod(nz,p2) /= 0 .or. mod(ny,p2) /= 0) call abort_run('nz and ny must be divisible by p2')
    if (nx/p1 < ng .or. nz/p2 < ng) call abort_run('local nx/p1 and nz/p2 must be >= 3 (halo width)')
    if (ny < 8) call abort_run('ny must be >= 8')
    periods = .true.
    call MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, .false., comm_cart, ierr)
    call MPI_Comm_rank(comm_cart, myid, ierr)
    call MPI_Cart_coords(comm_cart, myid, 2, coord, ierr)
    call MPI_Cart_shift(comm_cart, 0, 1, nbr_xm, nbr_xp, ierr)
    call MPI_Cart_shift(comm_cart, 1, 1, nbr_zm, nbr_zp, ierr)
    remain = [.true., .false.]
    call MPI_Cart_sub(comm_cart, remain, comm_x, ierr)
    remain = [.false., .true.]
    call MPI_Cart_sub(comm_cart, remain, comm_z, ierr)
    call init_comm_lib()
    nxl = nx/p1; nzl = nz/p2; nyx = ny/p1; nyz = ny/p2
    ioff = coord(1)*nxl; koff = coord(2)*nzl
    slab = (p1 == 1 .and. p2 <= nx/2)
    nhx = nx/2 + 1
    if (slab) then
      nhx = p2*((nx/2 + p2)/p2)                ! nx/2+1 rounded up to a multiple of p2 (<= nx)
      nxs = nhx/p2; xoffs = coord(2)*nxs       ! the rank in comm_z is coord(2)
    end if
    jlo = 1-ngy; jhi = ny+ngy
    nyt = jhi-jlo+1
    ! x: ng*nyt*nzl per direction; z: both directions of up to 3 fields in one exchange (halo_xz3)
    nh  = ng*nyt*max(nzl, 6*(nxl+2*ng))
    nt  = nxl*ny*nzl
    if (slab) nt = max(nt, 2*nhx*ny*nzl)      ! complex x-modes (real and imaginary parts)
    allocate(hbuf_s(nh), hbuf_r(nh), tbuf_s(nt), tbuf_r(nt))
    hbuf_s = 0; hbuf_r = 0; tbuf_s = 0; tbuf_r = 0
    !$acc enter data copyin(hbuf_s, hbuf_r, tbuf_s, tbuf_r)
    ! one exchange of each kind before the time steps: NCCL (and GPU-aware MPI) set up the
    ! connection to a peer at the first message (P2P/CUMEM on a GH200 node: ~0.1-0.7 s), which
    ! otherwise falls into the first time step and the timers
    if (p1 > 1) then
      call sendrecv_dev(hbuf_s, hbuf_r, ng*nyt*nzl, nbr_xp, nbr_xm, 11)
      call sendrecv_dev(hbuf_s, hbuf_r, ng*nyt*nzl, nbr_xm, nbr_xp, 12)
      call alltoall_dev(tbuf_s, tbuf_r, size(tbuf_s)/p1, size(tbuf_s), comm_x)
    end if
    if (p2 > 1) then
      call sendrecv2_dev(hbuf_s, hbuf_r, size(hbuf_s), 3*ng*nyt*(nxl+2*ng), nbr_zp, nbr_zm)
      call alltoall_dev(tbuf_s, tbuf_r, size(tbuf_s)/p2, size(tbuf_s), comm_z)
    end if
  end subroutine decomp_init
  !
  ! one GPU per MPI rank: round-robin over the node-local ranks
  ! (harmless if Slurm already restricts each rank to a single GPU)
  subroutine select_device()
#ifdef _OPENACC
    integer :: comm_node, lrank, ndev, ierr, mydev, hlen, r, q, wrank, wsize, st
    integer(acc_device_kind) :: dtype
    character(len=MPI_MAX_PROCESSOR_NAME) :: host
    character(len=64)  :: cvd
    character(len=200) :: line
    character(len=200), allocatable :: lines(:)
    character(len=MPI_MAX_PROCESSOR_NAME+12) :: key
    character(len=MPI_MAX_PROCESSOR_NAME+12), allocatable :: keys(:)
    call MPI_Comm_rank(MPI_COMM_WORLD, wrank, ierr)
    call MPI_Comm_size(MPI_COMM_WORLD, wsize, ierr)
    call MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, comm_node, ierr)
    call MPI_Comm_rank(comm_node, lrank, ierr)
    call MPI_Comm_free(comm_node, ierr)
    dtype = acc_get_device_type()
    ndev  = acc_get_num_devices(dtype)
    mydev = -1
    if (ndev > 0) then
      mydev = mod(lrank, ndev)
#ifdef _NCCL
      if (dtype /= acc_device_host) ierr = s4_set_device(mydev)   ! NCCL uses the current CUDA device
#endif
      call acc_set_device_num(mydev, dtype)
    end if
    ! report the GPU of every rank (two ranks on one GPU would be slow and is flagged)
    call MPI_Get_processor_name(host, hlen, ierr)
    call get_environment_variable('CUDA_VISIBLE_DEVICES', cvd, status=st)
    if (st /= 0) cvd = '(unset)'
    write(line,'(a,i0,a,a,a,i0,a,i0,a,i0,a,a)') ' rank ', wrank, ' on ', trim(host), ': local rank ', lrank, &
         ', sees ', ndev, ' device(s), uses device ', mydev, ', CUDA_VISIBLE_DEVICES=', trim(cvd)
    write(key,'(a,a,i0,a,a)') trim(host), ':', mydev, ':', trim(cvd)
    allocate(lines(0:wsize-1), keys(0:wsize-1))
    call MPI_Gather(line, len(line), MPI_CHARACTER, lines, len(line), MPI_CHARACTER, 0, MPI_COMM_WORLD, ierr)
    call MPI_Gather(key, len(key), MPI_CHARACTER, keys, len(key), MPI_CHARACTER, 0, MPI_COMM_WORLD, ierr)
    if (wrank == 0) then
      do r = 0, min(wsize-1, 63)
        write(*,'(a)') trim(lines(r))
      end do
      if (wsize > 64) write(*,'(a,i0,a)') ' ... (', wsize-64, ' more ranks)'
      do r = 0, wsize-1
        do q = r+1, wsize-1
          if (keys(r) == keys(q) .and. ndev > 0 .and. dtype /= acc_device_host) then
            write(*,'(a,i0,a,i0,a)') ' WARNING: ranks ', r, ' and ', q, ' use the same GPU'
          end if
        end do
      end do
    end if
    deallocate(lines, keys)
#endif
  end subroutine select_device
  !
  ! transposes and halo exchanges between ranks: NCCL or GPU-aware MPI (transpose_lib in &parallel)
  subroutine init_comm_lib()
    character(len=12) :: lib
    lib = transpose_lib
    if (lib == 'cudecomp' .or. lib == 'diezdecomp') lib = 'auto'    ! HiCHAN values: the default here
#ifdef _NCCL
    use_nccl = (lib /= 'mpi')
#else
    if (lib == 'nccl') call abort_run("transpose_lib = 'nccl', but stag4dns was built without NCCL (make GPU=1)")
    use_nccl = .false.
#endif
    if (lib /= 'auto' .and. lib /= 'mpi' .and. lib /= 'nccl') &
      call abort_run("transpose_lib must be 'auto', 'nccl' or 'mpi'")
#ifdef _NCCL
    if (use_nccl) then
#ifdef _GPU
      nstream = int(acc_get_cuda_stream(acc_async_sync), c_intptr_t)
      nstream_c = int(acc_get_cuda_stream(q_comm), c_intptr_t)
#endif
      call nccl_comm(comm_cart, nc_cart)
      call nccl_comm(comm_x, nc_x)
      call nccl_comm(comm_z, nc_z)
    end if
#endif
    if (myid == 0) write(*,'(a,a)') '  transposes and halo exchanges: ', &
      trim(merge('NCCL               ', 'MPI (GPU-aware MPI)', use_nccl))
  end subroutine init_comm_lib
  !
#ifdef _NCCL
  ! NCCL communicator with the ranks of the MPI communicator comm (rank 0 makes the id, MPI broadcasts it)
  subroutine nccl_comm(comm, nc)
    integer, intent(in) :: comm
    type(c_ptr), intent(out) :: nc
    character(kind=c_char) :: id(128)
    integer :: r, n, ierr, e
    call MPI_Comm_rank(comm, r, ierr)
    call MPI_Comm_size(comm, n, ierr)
    e = 0
    if (r == 0) e = s4_nccl_unique_id(id)
    call nccl_check(e, 'ncclGetUniqueId')
    call MPI_Bcast(id, 128, MPI_CHARACTER, 0, comm, ierr)
    e = s4_nccl_init(nc, n, id, r)
    call nccl_check(e, 'ncclCommInitRank')
  end subroutine nccl_comm
  !
  subroutine nccl_check(e, what)
    integer, intent(in) :: e
    character(len=*), intent(in) :: what
    character(kind=c_char) :: buf(200)
    character(len=200) :: msg
    integer :: k
    if (e == 0) return
    call s4_nccl_errstr(e, buf, 200)
    msg = ''
    do k = 1, 200
      if (buf(k) == c_null_char) exit
      msg(k:k) = buf(k)
    end do
    call abort_run(what//' failed: '//trim(msg)//' (NCCL_DEBUG=INFO for details; transpose_lib = ''mpi'' avoids NCCL)')
  end subroutine nccl_check
#endif
  !
  subroutine decomp_finalize()
    integer :: e
#ifdef _NCCL
    if (use_nccl) then
      e = s4_nccl_destroy(nc_cart); e = s4_nccl_destroy(nc_x); e = s4_nccl_destroy(nc_z)
    end if
#endif
    e = 0
    !$acc exit data delete(hbuf_s, hbuf_r, tbuf_s, tbuf_r)
    deallocate(hbuf_s, hbuf_r, tbuf_s, tbuf_r)
  end subroutine decomp_finalize
  !
  !---------------------------------------------------------------------
  ! GPU-aware MPI wrappers: device addresses of (non-allocatable) dummies
  !---------------------------------------------------------------------
  subroutine sendrecv_dev(sb, rb, n, dest, src, tag)
    integer,  intent(in) :: n, dest, src, tag
    real(rp), intent(inout), target :: sb(n), rb(n)
    integer :: ierr
#ifdef _NCCL
    if (use_nccl) then
      !$acc host_data use_device(sb, rb)
      ierr = s4_nccl_sendrecv(c_loc(sb), int(n, c_long_long), dest, c_loc(rb), src, nc_cart, nstream)
      !$acc end host_data
      call nccl_check(ierr, 'NCCL send/receive (halo exchange)')
      return
    end if
#endif
    !$acc host_data use_device(sb, rb)
    call MPI_Sendrecv(sb, n, MPI_DOUBLE_PRECISION, dest, tag, &
                      rb, n, MPI_DOUBLE_PRECISION, src,  tag, comm_cart, MPI_STATUS_IGNORE, ierr)
    !$acc end host_data
  end subroutine sendrecv_dev
  !
  ! sb(1:m) -> dp, sb(m+1:2m) -> dm; rb(1:m) <- dm, rb(m+1:2m) <- dp
  subroutine sendrecv2_dev(sb, rb, nb, m, dp, dm)
    integer,  intent(in) :: nb, m, dp, dm
    real(rp), intent(inout), target :: sb(nb), rb(nb)
    integer :: ierr, req(4)
#ifdef _NCCL
    if (use_nccl) then
      !$acc host_data use_device(sb, rb)
      ierr = s4_nccl_sendrecv2(c_loc(sb(1)), c_loc(sb(m+1)), int(m, c_long_long), dp, dm, &
                               c_loc(rb(1)), c_loc(rb(m+1)), nc_cart, nstream)
      !$acc end host_data
      call nccl_check(ierr, 'NCCL send/receive (halo exchange)')
      return
    end if
#endif
    !$acc host_data use_device(sb, rb)
    call MPI_Irecv(rb(1),   m, MPI_DOUBLE_PRECISION, dm, 31, comm_cart, req(1), ierr)
    call MPI_Irecv(rb(m+1), m, MPI_DOUBLE_PRECISION, dp, 32, comm_cart, req(2), ierr)
    call MPI_Isend(sb(1),   m, MPI_DOUBLE_PRECISION, dp, 31, comm_cart, req(3), ierr)
    call MPI_Isend(sb(m+1), m, MPI_DOUBLE_PRECISION, dm, 32, comm_cart, req(4), ierr)
    call MPI_Waitall(4, req, MPI_STATUSES_IGNORE, ierr)
    !$acc end host_data
  end subroutine sendrecv2_dev
  !
  subroutine alltoall_dev(sb, rb, blk, ntot, comm)
    integer,  intent(in) :: blk, ntot, comm
    real(rp), intent(inout), target :: sb(ntot), rb(ntot)
    integer :: ierr, n
#ifdef _NCCL
    type(c_ptr) :: nc
    if (use_nccl) then
      nc = nc_z; if (comm == comm_x) nc = nc_x
      call MPI_Comm_size(comm, n, ierr)
      !$acc host_data use_device(sb, rb)
      ierr = s4_nccl_alltoall(c_loc(sb), c_loc(rb), int(blk, c_long_long), n, nc, nstream)
      !$acc end host_data
      call nccl_check(ierr, 'NCCL all-to-all (transpose)')
      return
    end if
#endif
    n = 0
    !$acc host_data use_device(sb, rb)
    call MPI_Alltoall(sb, blk, MPI_DOUBLE_PRECISION, rb, blk, MPI_DOUBLE_PRECISION, comm, ierr)
    !$acc end host_data
  end subroutine alltoall_dev
  !
  ! one piece of a pipelined slab transpose in comm_z: sb(p*blk+off+1 : p*blk+off+cnt) -> rank p,
  ! rb(p*blk+off+1 : ...) <- rank p; enqueued on queue q_comm, no wait (NCCL only)
  subroutine alltoall_piece(sb, rb, ntot, off, cnt, blk)
    integer,  intent(in) :: ntot, off, cnt, blk
    real(rp), intent(inout), target :: sb(ntot), rb(ntot)
#ifdef _NCCL
    integer :: ierr
    !$acc host_data use_device(sb, rb)
    ierr = s4_nccl_alltoall_s(c_loc(sb(off+1)), c_loc(rb(off+1)), int(cnt, c_long_long), &
                              int(blk, c_long_long), p2, nc_z, nstream_c)
    !$acc end host_data
    call nccl_check(ierr, 'NCCL all-to-all (transpose piece)')
#else
    call abort_run('alltoall_piece needs NCCL')
#endif
  end subroutine alltoall_piece
  !
  ! number of pieces of the slab transposes (pipelining needs NCCL)
  integer function tr_pieces()
    tr_pieces = 1
    if (use_nccl) tr_pieces = max(1, min(tr_chunks, ny))
  end function tr_pieces
  !
  !---------------------------------------------------------------------
  ! halo exchange in x and z (periodic) of a field with full y range
  !---------------------------------------------------------------------
  ! halo_xz2/halo_xz3: two/three fields with one z exchange (both directions and all fields in one
  ! NCCL group: one synchronisation instead of two per field)
  subroutine halo_xz(a)
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    call halo_x(a)
    if (p2 == 1) then
      call halo_z_local(a)
    else
      call hz_pack(a, 0, 1); call hz_exchange(1); call hz_unpack(a, 0, 1)
    end if
  end subroutine halo_xz
  !
  subroutine halo_xz2(a, b)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: a, b
    call halo_x(a); call halo_x(b)
    if (p2 == 1) then
      call halo_z_local(a); call halo_z_local(b)
    else
      call hz_pack(a, 0, 2); call hz_pack(b, 1, 2)
      call hz_exchange(2)
      call hz_unpack(a, 0, 2); call hz_unpack(b, 1, 2)
    end if
  end subroutine halo_xz2
  !
  subroutine halo_xz3(a, b, c)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: a, b, c
    call halo_x(a); call halo_x(b); call halo_x(c)
    if (p2 == 1) then
      call halo_z_local(a); call halo_z_local(b); call halo_z_local(c)
    else
      call hz_pack(a, 0, 3); call hz_pack(b, 1, 3); call hz_pack(c, 2, 3)
      call hz_exchange(3)
      call hz_unpack(a, 0, 3); call hz_unpack(b, 1, 3); call hz_unpack(c, 2, 3)
    end if
  end subroutine halo_xz3
  !
  ! halo_xzn: u, v, w and the ns fields of s (e.g. the scalars) with one z exchange (one NCCL group);
  ! needs halo buffers for 3+ns fields (halo_bufs)
  subroutine halo_xzn(a, b, c, s, ns)
    integer, intent(in) :: ns
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: a, b, c
    real(rp), intent(inout) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng, ns)
    integer :: n, nf
    nf = 3 + ns
    call halo_x(a); call halo_x(b); call halo_x(c)
    do n = 1, ns
      call halo_x(s(:,:,:,n))
    end do
    if (p2 == 1) then
      call halo_z_local(a); call halo_z_local(b); call halo_z_local(c)
      do n = 1, ns
        call halo_z_local(s(:,:,:,n))
      end do
    else
      call hz_pack(a, 0, nf); call hz_pack(b, 1, nf); call hz_pack(c, 2, nf)
      do n = 1, ns
        call hz_pack(s(:,:,:,n), 2+n, nf)
      end do
      call hz_exchange(nf)
      call hz_unpack(a, 0, nf); call hz_unpack(b, 1, nf); call hz_unpack(c, 2, nf)
      do n = 1, ns
        call hz_unpack(s(:,:,:,n), 2+n, nf)
      end do
    end if
  end subroutine halo_xzn
  !
  ! halo buffers large enough for the z exchange of nf fields at once (decomp_init: 3)
  subroutine halo_bufs(nf)
    integer, intent(in) :: nf
    integer :: nh
    nh = ng*(jhi-jlo+1)*max(nzl, 2*nf*(nxl+2*ng))
    if (nh <= size(hbuf_s)) return
    !$acc exit data delete(hbuf_s, hbuf_r)
    deallocate(hbuf_s, hbuf_r)
    allocate(hbuf_s(nh), hbuf_r(nh))
    hbuf_s = 0; hbuf_r = 0
    !$acc enter data copyin(hbuf_s, hbuf_r)
  end subroutine halo_bufs
  !
  subroutine halo_x(a)
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    integer :: i, j, k, n, nyt, ierr, nxl_, ny0
    nxl_ = nxl; ny0 = jlo
    nyt = jhi-jlo+1
    if (p1 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl
        do j = jlo, jhi
          do i = 1, ng
            a(i-ng,  j, k) = a(nxl_-ng+i, j, k)
            a(nxl_+i, j, k) = a(i,         j, k)
          end do
        end do
      end do
      return
    end if
    n = ng*nyt*nzl
    ! --- send last ng interior planes to +x, receive left halo from -x
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl
      do j = jlo, jhi
        do i = 1, ng
          hbuf_s(i + ng*((j-ny0) + nyt*(k-1))) = a(nxl_-ng+i, j, k)
        end do
      end do
    end do
    call sendrecv_dev(hbuf_s, hbuf_r, n, nbr_xp, nbr_xm, 11)
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl
      do j = jlo, jhi
        do i = 1, ng
          a(i-ng, j, k) = hbuf_r(i + ng*((j-ny0) + nyt*(k-1)))
        end do
      end do
    end do
    ! --- send first ng interior planes to -x, receive right halo from +x
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl
      do j = jlo, jhi
        do i = 1, ng
          hbuf_s(i + ng*((j-ny0) + nyt*(k-1))) = a(i, j, k)
        end do
      end do
    end do
    call sendrecv_dev(hbuf_s, hbuf_r, n, nbr_xm, nbr_xp, 12)
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl
      do j = jlo, jhi
        do i = 1, ng
          a(nxl_+i, j, k) = hbuf_r(i + ng*((j-ny0) + nyt*(k-1)))
        end do
      end do
    end do
  end subroutine halo_x
  !
  ! z halos (full x range including the x halos: fills the corners). hbuf_s: [to +z: nf blocks][to -z: nf
  ! blocks], hbuf_r: [from -z][from +z], one block of n = ng*nyt*nxt per field (f = 0..nf-1)
  subroutine halo_z_local(a)
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    integer :: i, j, k, nzl_
    nzl_ = nzl
    !$acc parallel loop collapse(3) default(present)
    do k = 1, ng
      do j = jlo, jhi
        do i = 1-ng, nxl+ng
          a(i, j, k-ng)   = a(i, j, nzl_-ng+k)
          a(i, j, nzl_+k) = a(i, j, k)
        end do
      end do
    end do
  end subroutine halo_z_local
  !
  subroutine hz_pack(a, f, nf)
    real(rp), intent(in) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    integer, intent(in) :: f, nf
    integer :: i, j, k, n, nyt, nxt, nzl_, ny0, l, op, om
    nzl_ = nzl; ny0 = jlo
    nyt = jhi-jlo+1; nxt = nxl+2*ng; n = ng*nyt*nxt
    op = f*n; om = (nf+f)*n
    !$acc parallel loop collapse(3) default(present) private(l)
    do k = 1, ng
      do j = jlo, jhi
        do i = 1-ng, nxl+ng
          l = (i+ng) + nxt*((j-ny0) + nyt*(k-1))
          hbuf_s(op + l) = a(i, j, nzl_-ng+k)     ! last ng interior planes -> +z
          hbuf_s(om + l) = a(i, j, k)             ! first ng interior planes -> -z
        end do
      end do
    end do
  end subroutine hz_pack
  !
  subroutine hz_unpack(a, f, nf)
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    integer, intent(in) :: f, nf
    integer :: i, j, k, n, nyt, nxt, nzl_, ny0, l, om, op
    nzl_ = nzl; ny0 = jlo
    nyt = jhi-jlo+1; nxt = nxl+2*ng; n = ng*nyt*nxt
    om = f*n; op = (nf+f)*n
    !$acc parallel loop collapse(3) default(present) private(l)
    do k = 1, ng
      do j = jlo, jhi
        do i = 1-ng, nxl+ng
          l = (i+ng) + nxt*((j-ny0) + nyt*(k-1))
          a(i, j, k-ng)   = hbuf_r(om + l)        ! from -z (its last interior planes)
          a(i, j, nzl_+k) = hbuf_r(op + l)        ! from +z (its first interior planes)
        end do
      end do
    end do
  end subroutine hz_unpack
  !
  subroutine hz_exchange(nf)
    integer, intent(in) :: nf
    integer :: m
    m = nf*ng*(jhi-jlo+1)*(nxl+2*ng)
    call tic('halo:z_comm')
    call sendrecv2_dev(hbuf_s, hbuf_r, size(hbuf_s), m, nbr_zp, nbr_zm)
    call toc('halo:z_comm')
  end subroutine hz_exchange
  !
  !---------------------------------------------------------------------
  ! transposes y-pencil <-> x-pencil (inside comm_x, size p1)
  !---------------------------------------------------------------------
  subroutine transpose_y_to_x(ay, ax)
    real(rp), intent(in)  :: ay(nxl, ny, nzl)
    real(rp), intent(out) :: ax(nx, nyx, nzl)
    integer :: i, jj, k, r, blk, ierr, nxl_, nyx_, nzl_
    nxl_ = nxl; nyx_ = nyx; nzl_ = nzl
    if (p1 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do jj = 1, nyx_
          do i = 1, nxl_
            ax(i, jj, k) = ay(i, jj, k)
          end do
        end do
      end do
      return
    end if
    blk = nxl*nyx*nzl
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p1-1
      do k = 1, nzl_
        do jj = 1, nyx_
          do i = 1, nxl_
            tbuf_s(r*blk + i + nxl_*((jj-1) + nyx_*(k-1))) = ay(i, r*nyx_+jj, k)
          end do
        end do
      end do
    end do
    call alltoall_dev(tbuf_s, tbuf_r, blk, size(tbuf_s), comm_x)
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p1-1
      do k = 1, nzl_
        do jj = 1, nyx_
          do i = 1, nxl_
            ax(r*nxl_+i, jj, k) = tbuf_r(r*blk + i + nxl_*((jj-1) + nyx_*(k-1)))
          end do
        end do
      end do
    end do
  end subroutine transpose_y_to_x
  !
  subroutine transpose_x_to_y(ax, ay)
    real(rp), intent(in)  :: ax(nx, nyx, nzl)
    real(rp), intent(out) :: ay(nxl, ny, nzl)
    integer :: i, jj, k, r, blk, ierr, nxl_, nyx_, nzl_
    nxl_ = nxl; nyx_ = nyx; nzl_ = nzl
    if (p1 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do jj = 1, nyx_
          do i = 1, nxl_
            ay(i, jj, k) = ax(i, jj, k)
          end do
        end do
      end do
      return
    end if
    blk = nxl*nyx*nzl
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p1-1
      do k = 1, nzl_
        do jj = 1, nyx_
          do i = 1, nxl_
            tbuf_s(r*blk + i + nxl_*((jj-1) + nyx_*(k-1))) = ax(r*nxl_+i, jj, k)
          end do
        end do
      end do
    end do
    call alltoall_dev(tbuf_s, tbuf_r, blk, size(tbuf_s), comm_x)
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p1-1
      do k = 1, nzl_
        do jj = 1, nyx_
          do i = 1, nxl_
            ay(i, r*nyx_+jj, k) = tbuf_r(r*blk + i + nxl_*((jj-1) + nyx_*(k-1)))
          end do
        end do
      end do
    end do
  end subroutine transpose_x_to_y
  !
  !---------------------------------------------------------------------
  ! transposes y-pencil <-> z-pencil (inside comm_z, size p2)
  !---------------------------------------------------------------------
  subroutine transpose_y_to_z(ay, az)
    ! z-pencil stored with z fastest: az(nz, nxl, nyz)
    real(rp), intent(in)  :: ay(nxl, ny, nzl)
    real(rp), intent(out) :: az(nz, nxl, nyz)
    integer :: i, jj, k, r, blk, nxl_, nyz_, nzl_
    nxl_ = nxl; nyz_ = nyz; nzl_ = nzl
    if (p2 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do jj = 1, nyz_
        do i = 1, nxl_
          do k = 1, nzl_
            az(k, i, jj) = ay(i, jj, k)
          end do
        end do
      end do
      return
    end if
    blk = nxl*nyz*nzl
    ! pack: block r holds the rows r*nyz+1 .. (r+1)*nyz in the order (k, i, jj) of the receiving z-pencil
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p2-1
      do jj = 1, nyz_
        do i = 1, nxl_
          do k = 1, nzl_
            tbuf_s(r*blk + k + nzl_*((i-1) + nxl_*(jj-1))) = ay(i, r*nyz_+jj, k)
          end do
        end do
      end do
    end do
    call alltoall_dev(tbuf_s, tbuf_r, blk, size(tbuf_s), comm_z)
    ! unpack: block r is the z-range r*nzl+1 .. (r+1)*nzl (contiguous in z)
    !$acc parallel loop collapse(4) default(present)
    do jj = 1, nyz_
      do i = 1, nxl_
        do r = 0, p2-1
          do k = 1, nzl_
            az(r*nzl_+k, i, jj) = tbuf_r(r*blk + k + nzl_*((i-1) + nxl_*(jj-1)))
          end do
        end do
      end do
    end do
  end subroutine transpose_y_to_z
  !
  subroutine transpose_z_to_y(az, ay)
    real(rp), intent(in)  :: az(nz, nxl, nyz)
    real(rp), intent(out) :: ay(nxl, ny, nzl)
    integer :: i, jj, k, r, blk, nxl_, nyz_, nzl_
    nxl_ = nxl; nyz_ = nyz; nzl_ = nzl
    if (p2 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do jj = 1, nyz_
          do i = 1, nxl_
            ay(i, jj, k) = az(k, i, jj)
          end do
        end do
      end do
      return
    end if
    blk = nxl*nyz*nzl
    !$acc parallel loop collapse(4) default(present)
    do jj = 1, nyz_
      do i = 1, nxl_
        do r = 0, p2-1
          do k = 1, nzl_
            tbuf_s(r*blk + k + nzl_*((i-1) + nxl_*(jj-1))) = az(r*nzl_+k, i, jj)
          end do
        end do
      end do
    end do
    call alltoall_dev(tbuf_s, tbuf_r, blk, size(tbuf_s), comm_z)
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p2-1
      do k = 1, nzl_
        do jj = 1, nyz_
          do i = 1, nxl_
            ay(i, r*nyz_+jj, k) = tbuf_r(r*blk + k + nzl_*((i-1) + nxl_*(jj-1)))
          end do
        end do
      end do
    end do
  end subroutine transpose_z_to_y
  !
  !---------------------------------------------------------------------
  ! transposes y-pencil <-> s-pencil of the complex x-transforms (slab Poisson solver, p1 = 1;
  ! inside comm_z): ay(nx/2+1, ny, nzl) <-> as(nz, nxs, ny) (modes beyond nx/2+1: zero / dropped).  Block r of the all-to-all is the mode
  ! range r*nxs+1..(r+1)*nxs of the y-pencil, ordered (k, i, j) as in the s-pencil, so that the
  ! s-pencil side is contiguous; the strided accesses are reads.  The buffers hold the real and
  ! imaginary parts of element e at 2e-1 and 2e.
  !---------------------------------------------------------------------
  subroutine transpose_y_to_s(ay, as)
    complex(rp), intent(in)  :: ay(nx/2+1, ny, nzl)
    complex(rp), intent(out) :: as(nz, nxs, ny)
    integer :: i, j, k, r, e, blk, nxs_, ny_, nzl_, c, nch, ja, jb, ib, kb, ii, kk, nib, nkb, qu, nxh
    complex(rp) :: a
    nxs_ = nxs; ny_ = ny; nzl_ = nzl; nxh = nx/2 + 1
    if (p2 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do j = 1, ny_
        do i = 1, nxs_
          do k = 1, nzl_
            if (i <= nxh) then
              as(k, i, j) = ay(i, j, k)
            else
              as(k, i, j) = (0._rp, 0._rp)
            end if
          end do
        end do
      end do
      return
    end if
    blk = nxs*ny*nzl                           ! complex elements per block (2*blk reals)
    nch = tr_pieces()
    qu = 0
#ifdef _OPENACC
    qu = acc_async_sync
    if (nch > 1) qu = q_unp
#endif
    ! pieces j = ja..jb: packing (synchronous queue) of piece c overlaps NCCL (q_comm) of piece c-1 and
    ! unpacking (q_unp) of piece c-2
    nib = (nxs_+7)/8; nkb = (nzl_+31)/32
    do c = 1, nch
      ja = (c-1)*ny_/nch + 1; jb = c*ny_/nch
      ! packing in 8 x 32 tiles of (i, k): writes contiguous in k, reads of the tile from the L1 cache
      !$acc parallel loop gang collapse(4) vector_length(256) default(present)
      do r = 0, p2-1
        do j = ja, jb
          do ib = 0, nib-1
            do kb = 0, nkb-1
              !$acc loop vector collapse(2) private(i, k, e, a)
              do ii = 1, 8
                do kk = 1, 32
                  i = ib*8 + ii; k = kb*32 + kk
                  if (i <= nxs_ .and. k <= nzl_) then
                    a = (0._rp, 0._rp)
                    if (r*nxs_+i <= nxh) a = ay(r*nxs_+i, j, k)
                    e = r*blk + k + nzl_*((i-1) + nxs_*(j-1))
                    tbuf_s(2*e-1) = real(a, rp)
                    tbuf_s(2*e)   = aimag(a)
                  end if
                end do
              end do
            end do
          end do
        end do
      end do
      if (nch == 1) then
        call alltoall_dev(tbuf_s, tbuf_r, 2*blk, size(tbuf_s), comm_z)
      else
        call alltoall_piece(tbuf_s, tbuf_r, size(tbuf_s), 2*nxs_*nzl_*(ja-1), 2*nxs_*nzl_*(jb-ja+1), 2*blk)
        !$acc wait(q_comm) async(q_unp)
      end if
      !$acc parallel loop collapse(4) default(present) private(e) async(qu)
      do j = ja, jb
        do i = 1, nxs_
          do r = 0, p2-1
            do k = 1, nzl_
              e = r*blk + k + nzl_*((i-1) + nxs_*(j-1))
              as(r*nzl_+k, i, j) = cmplx(tbuf_r(2*e-1), tbuf_r(2*e), rp)
            end do
          end do
        end do
      end do
    end do
    if (nch > 1) then
      !$acc wait(q_unp)
    end if
  end subroutine transpose_y_to_s
  !
  subroutine transpose_s_to_y(as, ay)
    complex(rp), intent(in)  :: as(nz, nxs, ny)
    complex(rp), intent(out) :: ay(nx/2+1, ny, nzl)
    integer :: i, j, k, r, e, blk, nxs_, ny_, nzl_, c, nch, ja, jb, ib, kb, ii, kk, nib, nkb, qu, nxh
    complex(rp) :: a
    nxs_ = nxs; ny_ = ny; nzl_ = nzl; nxh = nx/2 + 1
    if (p2 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do j = 1, ny_
          do i = 1, nxs_
            if (i <= nxh) ay(i, j, k) = as(k, i, j)
          end do
        end do
      end do
      return
    end if
    blk = nxs*ny*nzl
    nch = tr_pieces()
    qu = 0
#ifdef _OPENACC
    qu = acc_async_sync
    if (nch > 1) qu = q_unp
#endif
    nib = (nxs_+31)/32; nkb = (nzl_+7)/8
    do c = 1, nch
      ja = (c-1)*ny_/nch + 1; jb = c*ny_/nch
      !$acc parallel loop collapse(4) default(present) private(e, a)
      do j = ja, jb
        do i = 1, nxs_
          do r = 0, p2-1
            do k = 1, nzl_
              a = as(r*nzl_+k, i, j)
              e = r*blk + k + nzl_*((i-1) + nxs_*(j-1))
              tbuf_s(2*e-1) = real(a, rp)
              tbuf_s(2*e)   = aimag(a)
            end do
          end do
        end do
      end do
      if (nch == 1) then
        call alltoall_dev(tbuf_s, tbuf_r, 2*blk, size(tbuf_s), comm_z)
      else
        call alltoall_piece(tbuf_s, tbuf_r, size(tbuf_s), 2*nxs_*nzl_*(ja-1), 2*nxs_*nzl_*(jb-ja+1), 2*blk)
        !$acc wait(q_comm) async(q_unp)
      end if
      ! unpacking in 32 x 8 tiles of (i, k): writes contiguous in i, reads of the tile from the L1 cache
      !$acc parallel loop gang collapse(4) vector_length(256) default(present) async(qu)
      do r = 0, p2-1
        do j = ja, jb
          do kb = 0, nkb-1
            do ib = 0, nib-1
              !$acc loop vector collapse(2) private(i, k, e)
              do kk = 1, 8
                do ii = 1, 32
                  i = ib*32 + ii; k = kb*8 + kk
                  if (i <= nxs_ .and. k <= nzl_ .and. r*nxs_+i <= nxh) then
                    e = r*blk + k + nzl_*((i-1) + nxs_*(j-1))
                    ay(r*nxs_+i, j, k) = cmplx(tbuf_r(2*e-1), tbuf_r(2*e), rp)
                  end if
                end do
              end do
            end do
          end do
        end do
      end do
    end do
    if (nch > 1) then
      !$acc wait(q_unp)
    end if
  end subroutine transpose_s_to_y
end module mod_decomp
