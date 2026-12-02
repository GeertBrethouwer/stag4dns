!-----------------------------------------------------------------------
! stag4dns -- time-averaged statistics in the format of HiCHAN's stats.dat
!
! Columns: y  U V W uu vv ww uv uw vw P pp  [S_n s_ns_n us_n vs_n ws_n]
! (fluctuation moments <f'g'> about the instantaneous plane average,
! time-weighted averages), written at the ny grid points of HiCHAN, i.e.
! at the cell faces y_f(0..ny) including the walls.  The moments are
! accumulated at the cell centres (all velocities interpolated there with
! 4th-order interpolation) and interpolated to the faces with 4-point
! weights; at the walls the known values are imposed (no-slip, Dirichlet
! scalars).  The state of the averages can be stored with a restart file.
!-----------------------------------------------------------------------
module mod_stats
  use mpi
  use mod_types
  use mod_decomp
  use mod_grid, only: yc, yf, interp_weights
  implicit none
  private
  public :: stats_init, stats_accumulate, stats_write, stats_state_write, stats_state_read, nq
  integer :: nq, ns
  real(rp), allocatable :: ssum(:,:)        ! (ny cells, nq)
  real(rp) :: tsum = 0._rp
  integer  :: nsamp = 0
  character(len=12), allocatable :: qname(:)
contains
  subroutine stats_init(nscal)
    integer, intent(in) :: nscal
    integer :: n
    character(len=4) :: cs
    ns = nscal
    nq = 11 + 5*nscal
    allocate(ssum(ny,nq), qname(nq))
    ssum = 0
    qname(1:11) = [character(len=12) :: 'U','V','W','uu','vv','ww','uv','uw','vw','P','pp']
    do n = 1, nscal
      write(cs,'(i0)') n
      qname(11+5*(n-1)+1) = 'S'//trim(cs)
      qname(11+5*(n-1)+2) = 's'//trim(cs)//'s'//trim(cs)
      qname(11+5*(n-1)+3) = 'us'//trim(cs)
      qname(11+5*(n-1)+4) = 'vs'//trim(cs)
      qname(11+5*(n-1)+5) = 'ws'//trim(cs)
    end do
  end subroutine stats_init
  !
  ! add one sample with weight wt (the time it represents)
  subroutine stats_accumulate(u, v, w, p, sc, wt)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p
    real(rp), intent(in) :: sc(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng, *)
    real(rp), intent(in) :: wt
    real(rp) :: loc(ny,11), glob(ny,11), locs(ny,8), globs(ny,8), q(ny,11+5*16)
    real(rp) :: a1_, a2, a3_, a4, a5, a6, a7, a8, a9, a10, a11, uc, vc, wc, sv
    real(rp) :: rn
    integer  :: i, j, k, n, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    rn = 1._rp/(real(nx,rp)*real(nz,rp))
    !$acc data create(loc)
    !$acc parallel loop gang default(present) private(a1_,a2,a3_,a4,a5,a6,a7,a8,a9,a10,a11)
    do j = 1, ny_
      a1_ = 0; a2 = 0; a3_ = 0; a4 = 0; a5 = 0; a6 = 0; a7 = 0; a8 = 0; a9 = 0; a10 = 0; a11 = 0
      !$acc loop vector collapse(2) reduction(+:a1_,a2,a3_,a4,a5,a6,a7,a8,a9,a10,a11) private(uc,vc,wc)
      do k = 1, nzl_
        do i = 1, nxl_
          uc = b1*(u(i-1,j,k)+u(i,j,k)) - b3*(u(i-2,j,k)+u(i+1,j,k))
          vc = b1*(v(i,j-1,k)+v(i,j,k)) - b3*(v(i,j-2,k)+v(i,j+1,k))
          wc = b1*(w(i,j,k-1)+w(i,j,k)) - b3*(w(i,j,k-2)+w(i,j,k+1))
          a1_ = a1_ + uc; a2 = a2 + vc; a3_ = a3_ + wc
          a4 = a4 + uc*uc; a5 = a5 + vc*vc; a6 = a6 + wc*wc
          a7 = a7 + uc*vc; a8 = a8 + uc*wc; a9 = a9 + vc*wc
          a10 = a10 + p(i,j,k); a11 = a11 + p(i,j,k)**2
        end do
      end do
      loc(j,1) = a1_; loc(j,2) = a2; loc(j,3) = a3_; loc(j,4) = a4; loc(j,5) = a5; loc(j,6) = a6
      loc(j,7) = a7; loc(j,8) = a8; loc(j,9) = a9; loc(j,10) = a10; loc(j,11) = a11
    end do
    !$acc update self(loc)
    !$acc end data
    call MPI_Allreduce(loc, glob, 11*ny, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    glob = glob*rn
    ! means and fluctuation moments
    q(:,1:3) = glob(:,1:3)
    q(:,4) = glob(:,4) - glob(:,1)**2
    q(:,5) = glob(:,5) - glob(:,2)**2
    q(:,6) = glob(:,6) - glob(:,3)**2
    q(:,7) = glob(:,7) - glob(:,1)*glob(:,2)
    q(:,8) = glob(:,8) - glob(:,1)*glob(:,3)
    q(:,9) = glob(:,9) - glob(:,2)*glob(:,3)
    q(:,10) = glob(:,10)
    q(:,11) = glob(:,11) - glob(:,10)**2
    do n = 1, ns
      call scalar_sums(sc(:,:,:,n))
      call MPI_Allreduce(locs, globs, 8*ny, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
      globs = globs*rn
      q(:,11+5*(n-1)+1) = globs(:,1)
      q(:,11+5*(n-1)+2) = globs(:,2) - globs(:,1)**2
      q(:,11+5*(n-1)+3) = globs(:,3) - glob(:,1)*globs(:,1)
      q(:,11+5*(n-1)+4) = globs(:,4) - glob(:,2)*globs(:,1)
      q(:,11+5*(n-1)+5) = globs(:,5) - glob(:,3)*globs(:,1)
    end do
    ssum(:,1:nq) = ssum(:,1:nq) + wt*q(:,1:nq)
    tsum = tsum + wt
    nsamp = nsamp + 1
  contains
    subroutine scalar_sums(s)
      real(rp), intent(in) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
      real(rp) :: c1, c2, c3, c4, c5
      locs = 0
      !$acc data create(locs)
      !$acc parallel loop gang default(present) private(c1,c2,c3,c4,c5)
      do j = 1, ny_
        c1 = 0; c2 = 0; c3 = 0; c4 = 0; c5 = 0
        !$acc loop vector collapse(2) reduction(+:c1,c2,c3,c4,c5) private(uc,vc,wc,sv)
        do k = 1, nzl_
          do i = 1, nxl_
            uc = b1*(u(i-1,j,k)+u(i,j,k)) - b3*(u(i-2,j,k)+u(i+1,j,k))
            vc = b1*(v(i,j-1,k)+v(i,j,k)) - b3*(v(i,j-2,k)+v(i,j+1,k))
            wc = b1*(w(i,j,k-1)+w(i,j,k)) - b3*(w(i,j,k-2)+w(i,j,k+1))
            sv = s(i,j,k)
            c1 = c1 + sv; c2 = c2 + sv*sv; c3 = c3 + uc*sv; c4 = c4 + vc*sv; c5 = c5 + wc*sv
          end do
        end do
        locs(j,1) = c1; locs(j,2) = c2; locs(j,3) = c3; locs(j,4) = c4; locs(j,5) = c5
      end do
      !$acc update self(locs)
      !$acc end data
    end subroutine scalar_sums
  end subroutine stats_accumulate
  !
  ! write <data_dir>/stats.dat (rank 0)
  subroutine stats_write(fname, time, uwb, uwt, sbcb, sbct, svb, svt)
    character(len=*), intent(in) :: fname
    real(rp), intent(in) :: time, uwb, uwt
    character(len=1), intent(in) :: sbcb(*), sbct(*)
    real(rp), intent(in) :: svb(*), svt(*)
    real(rp) :: avg(ny,nq), fq(0:ny,nq), wts(4)
    integer  :: idx(4), j, q, n, iu, base
    character(len=32) :: fmt
    if (myid /= 0 .or. nsamp == 0) return
    avg = ssum(:,1:nq)/tsum
    do j = 0, ny
      call interp_weights(yf(j), ny, yc(1:ny), idx, wts)
      do q = 1, nq
        fq(j,q) = sum(wts*avg(idx,q))
      end do
    end do
    ! known wall values
    do j = 0, ny, ny
      fq(j,1) = merge(uwb, uwt, j == 0)
      fq(j,2:9) = 0._rp
      do n = 1, ns
        base = 11+5*(n-1)
        fq(j,base+3:base+5) = 0._rp
        if (j == 0 .and. sbcb(n) == 'D') then
          fq(j,base+1) = svb(n); fq(j,base+2) = 0._rp
        else if (j == ny .and. sbct(n) == 'D') then
          fq(j,base+1) = svt(n); fq(j,base+2) = 0._rp
        end if
      end do
    end do
    open(newunit=iu, file=fname, status='replace', action='write')
    write(iu,'(a,es14.6,a,es14.6,a,i0)') '# time-averaged profiles; t_end = ', time, &
         ', averaging time = ', tsum, ', samples = ', nsamp
    write(iu,'(a)') '# fluctuation moments are <f''g''>; P and pp are the pressure (stag4dns)'
    write(iu,'(a)', advance='no') '#            y'
    do q = 1, nq
      write(iu,'(a16)', advance='no') trim(qname(q))
    end do
    write(iu,*)
    write(fmt,'(a,i0,a)') '(', nq+1, 'es16.7e3)'
    do j = 0, ny
      write(iu,fmt) yf(j), (fq(j,q), q = 1, nq)
    end do
    close(iu)
  end subroutine stats_write
  !
  ! state of the averages, stored with a restart file: <base>.stats (rank 0)
  subroutine stats_state_write(base)
    character(len=*), intent(in) :: base
    integer :: iu
    if (myid /= 0) return
    open(newunit=iu, file=trim(base)//'.stats', form='unformatted', access='stream', status='replace')
    write(iu) ny, nq, nsamp, tsum, ssum
    close(iu)
  end subroutine stats_state_write
  !
  subroutine stats_state_read(base)
    character(len=*), intent(in) :: base
    integer :: iu, ios, ny_, nq_, ierr
    logical :: ok
    ok = .false.
    if (myid == 0) then
      open(newunit=iu, file=trim(base)//'.stats', form='unformatted', access='stream', status='old', &
           action='read', iostat=ios)
      if (ios == 0) then
        read(iu, iostat=ios) ny_, nq_
        if (ios == 0 .and. ny_ == ny .and. nq_ == nq) then
          read(iu, iostat=ios) nsamp, tsum, ssum
          ok = (ios == 0)
        end if
        close(iu)
      end if
      if (ok) then
        write(*,'(a,i0,a,es12.5)') ' statistics: continued from '//trim(base)//'.stats, samples ', nsamp, &
             ', averaging time ', tsum
      else
        write(*,'(a)') ' statistics: no (matching) '//trim(base)//'.stats, the averaging starts anew'
        nsamp = 0; tsum = 0; ssum = 0
      end if
    end if
    call MPI_Bcast(nsamp, 1, MPI_INTEGER, 0, MPI_COMM_WORLD, ierr)
    call MPI_Bcast(tsum, 1, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
    call MPI_Bcast(ssum, size(ssum), MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
  end subroutine stats_state_read
end module mod_stats
