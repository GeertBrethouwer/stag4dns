!-----------------------------------------------------------------------
! stag4dns -- 2D pencil decomposition, halo exchange and transposes
!
! Physical space lives in "y-pencils": every rank owns ALL wall-normal
! points and a block of (nx/p1) x (nz/p2) points in x and z.  Hence wall
! boundary closures and the banded Poisson solve in y are fully local.
!
!   y-pencil : (nxl, ny , nzl)   nxl = nx/p1, nzl = nz/p2
!   x-pencil : (nx , nyx, nzl)   nyx = ny/p1   (transpose inside comm_x)
!   z-pencil : (nxl, nyz, nz )   nyz = ny/p2   (transpose inside comm_z)
!
! All buffers are device resident; MPI is called on device addresses
! (GPU-aware MPI) through "host_data use_device".  With p1 = 1 (or p2 = 1)
! the corresponding transposes and halo exchanges are local device copies.
!-----------------------------------------------------------------------
module mod_decomp
  use mpi
  use mod_types
#ifdef _OPENACC
  use openacc
#endif
  implicit none
  private
  public :: myid, nproc, comm_cart, comm_x, comm_z, p1, p2, coord, &
            nx, ny, nz, nxl, nzl, nyx, nyz, ioff, koff, jlo, jhi, &
            decomp_init, decomp_finalize, halo_xz, &
            transpose_y_to_x, transpose_x_to_y, transpose_y_to_z, transpose_z_to_y, &
            abort_run
  integer :: myid, nproc, comm_cart, comm_x, comm_z
  integer :: p1, p2, coord(2)
  integer :: nbr_xm, nbr_xp, nbr_zm, nbr_zp
  integer :: nx, ny, nz, nxl, nzl, nyx, nyz, ioff, koff, jlo, jhi
  real(rp), allocatable :: hbuf_s(:), hbuf_r(:), tbuf_s(:), tbuf_r(:)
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
    integer :: ierr, dims(2), nyt, nh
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
    nxl = nx/p1; nzl = nz/p2; nyx = ny/p1; nyz = ny/p2
    ioff = coord(1)*nxl; koff = coord(2)*nzl
    jlo = 1-ngy; jhi = ny+ngy
    nyt = jhi-jlo+1
    nh  = ng*nyt*max(nzl, nxl+2*ng)
    allocate(hbuf_s(nh), hbuf_r(nh), tbuf_s(nxl*ny*nzl), tbuf_r(nxl*ny*nzl))
    hbuf_s = 0; hbuf_r = 0; tbuf_s = 0; tbuf_r = 0
    !$acc enter data copyin(hbuf_s, hbuf_r, tbuf_s, tbuf_r)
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
  subroutine decomp_finalize()
    !$acc exit data delete(hbuf_s, hbuf_r, tbuf_s, tbuf_r)
    deallocate(hbuf_s, hbuf_r, tbuf_s, tbuf_r)
  end subroutine decomp_finalize
  !
  !---------------------------------------------------------------------
  ! GPU-aware MPI wrappers: device addresses of (non-allocatable) dummies
  !---------------------------------------------------------------------
  subroutine sendrecv_dev(sb, rb, n, dest, src, tag)
    integer,  intent(in) :: n, dest, src, tag
    real(rp), intent(inout) :: sb(n), rb(n)
    integer :: ierr
    !$acc host_data use_device(sb, rb)
    call MPI_Sendrecv(sb, n, MPI_DOUBLE_PRECISION, dest, tag, &
                      rb, n, MPI_DOUBLE_PRECISION, src,  tag, comm_cart, MPI_STATUS_IGNORE, ierr)
    !$acc end host_data
  end subroutine sendrecv_dev
  !
  subroutine alltoall_dev(sb, rb, blk, ntot, comm)
    integer,  intent(in) :: blk, ntot, comm
    real(rp), intent(inout) :: sb(ntot), rb(ntot)
    integer :: ierr
    !$acc host_data use_device(sb, rb)
    call MPI_Alltoall(sb, blk, MPI_DOUBLE_PRECISION, rb, blk, MPI_DOUBLE_PRECISION, comm, ierr)
    !$acc end host_data
  end subroutine alltoall_dev
  !
  !---------------------------------------------------------------------
  ! halo exchange in x and z (periodic) of a field with full y range
  !---------------------------------------------------------------------
  subroutine halo_xz(a)
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    call halo_x(a)
    call halo_z(a)
  end subroutine halo_xz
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
  subroutine halo_z(a)
    ! exchanges full x range including x-halos (fills the corners)
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    integer :: i, j, k, n, nyt, nxt, ierr, nzl_, ny0
    nzl_ = nzl; ny0 = jlo
    nyt = jhi-jlo+1; nxt = nxl+2*ng
    if (p2 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, ng
        do j = jlo, jhi
          do i = 1-ng, nxl+ng
            a(i, j, k-ng)   = a(i, j, nzl_-ng+k)
            a(i, j, nzl_+k) = a(i, j, k)
          end do
        end do
      end do
      return
    end if
    n = ng*nyt*nxt
    !$acc parallel loop collapse(3) default(present)
    do k = 1, ng
      do j = jlo, jhi
        do i = 1-ng, nxl+ng
          hbuf_s((i+ng) + nxt*((j-ny0) + nyt*(k-1))) = a(i, j, nzl_-ng+k)
        end do
      end do
    end do
    call sendrecv_dev(hbuf_s, hbuf_r, n, nbr_zp, nbr_zm, 21)
    !$acc parallel loop collapse(3) default(present)
    do k = 1, ng
      do j = jlo, jhi
        do i = 1-ng, nxl+ng
          a(i, j, k-ng) = hbuf_r((i+ng) + nxt*((j-ny0) + nyt*(k-1)))
        end do
      end do
    end do
    !$acc parallel loop collapse(3) default(present)
    do k = 1, ng
      do j = jlo, jhi
        do i = 1-ng, nxl+ng
          hbuf_s((i+ng) + nxt*((j-ny0) + nyt*(k-1))) = a(i, j, k)
        end do
      end do
    end do
    call sendrecv_dev(hbuf_s, hbuf_r, n, nbr_zm, nbr_zp, 22)
    !$acc parallel loop collapse(3) default(present)
    do k = 1, ng
      do j = jlo, jhi
        do i = 1-ng, nxl+ng
          a(i, j, nzl_+k) = hbuf_r((i+ng) + nxt*((j-ny0) + nyt*(k-1)))
        end do
      end do
    end do
  end subroutine halo_z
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
    real(rp), intent(in)  :: ay(nxl, ny, nzl)
    real(rp), intent(out) :: az(nxl, nyz, nz)
    integer :: i, jj, k, r, blk, ierr, nxl_, nyz_, nzl_
    nxl_ = nxl; nyz_ = nyz; nzl_ = nzl
    if (p2 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do jj = 1, nyz_
          do i = 1, nxl_
            az(i, jj, k) = ay(i, jj, k)
          end do
        end do
      end do
      return
    end if
    blk = nxl*nyz*nzl
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p2-1
      do k = 1, nzl_
        do jj = 1, nyz_
          do i = 1, nxl_
            tbuf_s(r*blk + i + nxl_*((jj-1) + nyz_*(k-1))) = ay(i, r*nyz_+jj, k)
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
            az(i, jj, r*nzl_+k) = tbuf_r(r*blk + i + nxl_*((jj-1) + nyz_*(k-1)))
          end do
        end do
      end do
    end do
  end subroutine transpose_y_to_z
  !
  subroutine transpose_z_to_y(az, ay)
    real(rp), intent(in)  :: az(nxl, nyz, nz)
    real(rp), intent(out) :: ay(nxl, ny, nzl)
    integer :: i, jj, k, r, blk, ierr, nxl_, nyz_, nzl_
    nxl_ = nxl; nyz_ = nyz; nzl_ = nzl
    if (p2 == 1) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do jj = 1, nyz_
          do i = 1, nxl_
            ay(i, jj, k) = az(i, jj, k)
          end do
        end do
      end do
      return
    end if
    blk = nxl*nyz*nzl
    !$acc parallel loop collapse(4) default(present)
    do r = 0, p2-1
      do k = 1, nzl_
        do jj = 1, nyz_
          do i = 1, nxl_
            tbuf_s(r*blk + i + nxl_*((jj-1) + nyz_*(k-1))) = az(i, jj, r*nzl_+k)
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
            ay(i, r*nyz_+jj, k) = tbuf_r(r*blk + i + nxl_*((jj-1) + nyz_*(k-1)))
          end do
        end do
      end do
    end do
  end subroutine transpose_z_to_y
end module mod_decomp
