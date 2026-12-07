!-----------------------------------------------------------------------
! stag4dns -- real-to-real ("half-complex") FFTs in x (x-pencil) and z
! (z-pencil).  The z-pencil is stored with z fastest, pz(nz, nxl, nyz)
! (written in this order by the transposes), so that both transforms are
! contiguous batches.  Half-complex layout (FFTW R2HC convention):
!   a(1)       = Re c_0
!   a(m+1)     = Re c_m      m = 1..n/2
!   a(n-m+1)   = Im c_m      m = 1..n/2-1
! Because the periodic 4th-order Laplacian is a symmetric circulant,
! cosine and sine parts share the same eigenvalue: the Poisson problem
! stays real and the decomposition of wavenumbers is trivial.
!
!   CPU build : FFTW3 r2r plans
!   GPU build : cuFFT D2Z/Z2D (-D_GPU) + device pack/unpack kernels
! Transforms are unnormalised (normalisation done in the Poisson solver).
!-----------------------------------------------------------------------
module mod_fft
  use, intrinsic :: iso_c_binding
  use mod_types
  use mod_decomp, only: nx, nz, nxl, nyx, nyz, nzl
#ifdef _GPU
  use cufft
  use openacc
#endif
  implicit none
  private
  public :: fft_init, fft_finalize, fft_x_fwd, fft_x_bwd, fft_z_fwd, fft_z_bwd, fft_z_fwd_c, fft_z_bwd_c, czb
  ! z-transforms in complex form (slab Poisson solver): czb(m+1, i, j) = c_m, m = 0..nz/2, of the
  ! z-line (i, j); the band solve works on czb directly (no conversion to the half-complex layout)
  complex(rp), allocatable :: czb(:,:,:)
#ifdef _GPU
  integer :: pxf, pxb, pzf, pzb
  complex(rp), allocatable :: cxb(:,:,:)
#else
  include 'fftw3.f03'
  type(c_ptr) :: pxf, pxb, pzf, pzb
#endif
contains
  !
  subroutine fft_init(px, pz)
    real(rp), intent(inout) :: px(nx, nyx, nzl), pz(nz, nxl, nyz)
#ifdef _GPU
    integer :: istat, nb
    integer(acc_handle_kind) :: istream
    allocate(cxb(nx/2+1, nyx, nzl), czb(nz/2+1, nxl, nyz))
    !$acc enter data create(cxb, czb)
    ! x: contiguous transforms, batch = nyx*nzl
    istat = cufftPlanMany(pxf, 1, [nx], [nx], 1, nx, [nx/2+1], 1, nx/2+1, CUFFT_D2Z, nyx*nzl)
    istat = istat + cufftPlanMany(pxb, 1, [nx], [nx/2+1], 1, nx/2+1, [nx], 1, nx, CUFFT_Z2D, nyx*nzl)
    ! z: contiguous transforms (z fastest), batch = nxl*nyz
    nb = nxl*nyz
    istat = istat + cufftPlanMany(pzf, 1, [nz], [nz], 1, nz, [nz/2+1], 1, nz/2+1, CUFFT_D2Z, nb)
    istat = istat + cufftPlanMany(pzb, 1, [nz], [nz/2+1], 1, nz/2+1, [nz], 1, nz, CUFFT_Z2D, nb)
    ! all OpenACC kernels run on the synchronous queue: cuFFT uses the same CUDA stream
    istream = acc_get_cuda_stream(acc_async_sync)
    istat = istat + cufftSetStream(pxf, istream)
    istat = istat + cufftSetStream(pxb, istream)
    istat = istat + cufftSetStream(pzf, istream)
    istat = istat + cufftSetStream(pzb, istream)
    if (istat /= 0) write(*,*) 'stag4dns WARNING: cuFFT plan creation returned ', istat
#else
    allocate(czb(nz/2+1, nxl, nyz))
    !$acc enter data create(czb)
    ! x: also executed on the y-pencil (slab Poisson solver), hence FFTW_UNALIGNED
    pxf = fftw_plan_many_r2r(1, [nx], nyx*nzl, px, [nx], 1, nx, px, [nx], 1, nx, [FFTW_R2HC], &
                             ior(FFTW_ESTIMATE, FFTW_UNALIGNED))
    pxb = fftw_plan_many_r2r(1, [nx], nyx*nzl, px, [nx], 1, nx, px, [nx], 1, nx, [FFTW_HC2R], &
                             ior(FFTW_ESTIMATE, FFTW_UNALIGNED))
    pzf = fftw_plan_many_r2r(1, [nz], nxl*nyz, pz, [nz], 1, nz, pz, [nz], 1, nz, [FFTW_R2HC], FFTW_ESTIMATE)
    pzb = fftw_plan_many_r2r(1, [nz], nxl*nyz, pz, [nz], 1, nz, pz, [nz], 1, nz, [FFTW_HC2R], FFTW_ESTIMATE)
#endif
  end subroutine fft_init
  !
  subroutine fft_finalize()
#ifdef _GPU
    integer :: istat
    istat = cufftDestroy(pxf); istat = cufftDestroy(pxb)
    istat = cufftDestroy(pzf); istat = cufftDestroy(pzb)
    !$acc exit data delete(cxb, czb)
    deallocate(cxb, czb)
#else
    !$acc exit data delete(czb)
    deallocate(czb)
    call fftw_destroy_plan(pxf); call fftw_destroy_plan(pxb)
    call fftw_destroy_plan(pzf); call fftw_destroy_plan(pzb)
#endif
  end subroutine fft_finalize
  !
  subroutine fft_x_fwd(px)
    real(rp), intent(inout) :: px(nx, nyx, nzl)
#ifdef _GPU
    integer :: istat, i, j, k, m, n
    n = nx
    !$acc host_data use_device(px, cxb)
    istat = cufftExecD2Z(pxf, px, cxb)
    !$acc end host_data
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl
      do j = 1, nyx
        do i = 1, n
          m = i-1
          if (m <= n/2) then
            px(i,j,k) = real(cxb(m+1,j,k), rp)
          else
            px(i,j,k) = aimag(cxb(n-m+1,j,k))
          end if
        end do
      end do
    end do
#else
    call fftw_execute_r2r(pxf, px, px)
#endif
  end subroutine fft_x_fwd
  !
  subroutine fft_x_bwd(px)
    real(rp), intent(inout) :: px(nx, nyx, nzl)
#ifdef _GPU
    integer :: istat, j, k, m, n
    real(rp) :: re, im
    n = nx
    !$acc parallel loop collapse(3) default(present) private(re, im)
    do k = 1, nzl
      do j = 1, nyx
        do m = 0, n/2
          re = px(m+1,j,k)
          if (m == 0 .or. m == n/2) then
            im = 0._rp
          else
            im = px(n-m+1,j,k)
          end if
          cxb(m+1,j,k) = cmplx(re, im, rp)
        end do
      end do
    end do
    !$acc host_data use_device(px, cxb)
    istat = cufftExecZ2D(pxb, cxb, px)
    !$acc end host_data
#else
    call fftw_execute_r2r(pxb, px, px)
#endif
  end subroutine fft_x_bwd
  !
  subroutine fft_z_fwd(pz)
    real(rp), intent(inout) :: pz(nz, nxl, nyz)
#ifdef _GPU
    integer :: istat, i, j, k, m, n
    n = nz
    !$acc host_data use_device(pz, czb)
    istat = cufftExecD2Z(pzf, pz, czb)
    !$acc end host_data
    !$acc parallel loop collapse(3) default(present)
    do j = 1, nyz
      do i = 1, nxl
        do k = 1, n
          m = k-1
          if (m <= n/2) then
            pz(k,i,j) = real(czb(m+1,i,j), rp)
          else
            pz(k,i,j) = aimag(czb(n-m+1,i,j))
          end if
        end do
      end do
    end do
#else
    call fftw_execute_r2r(pzf, pz, pz)
#endif
  end subroutine fft_z_fwd
  !
  subroutine fft_z_bwd(pz)
    real(rp), intent(inout) :: pz(nz, nxl, nyz)
#ifdef _GPU
    integer :: istat, i, j, m, n
    real(rp) :: re, im
    n = nz
    !$acc parallel loop collapse(3) default(present) private(re, im)
    do j = 1, nyz
      do i = 1, nxl
        do m = 0, n/2
          re = pz(m+1,i,j)
          if (m == 0 .or. m == n/2) then
            im = 0._rp
          else
            im = pz(n-m+1,i,j)
          end if
          czb(m+1,i,j) = cmplx(re, im, rp)
        end do
      end do
    end do
    !$acc host_data use_device(pz, czb)
    istat = cufftExecZ2D(pzb, czb, pz)
    !$acc end host_data
#else
    call fftw_execute_r2r(pzb, pz, pz)
#endif
  end subroutine fft_z_bwd
  !
  ! forward z-transform into czb (pz unchanged on the GPU)
  subroutine fft_z_fwd_c(pz)
    real(rp), intent(inout) :: pz(nz, nxl, nyz)
#ifdef _GPU
    integer :: istat
    !$acc host_data use_device(pz, czb)
    istat = cufftExecD2Z(pzf, pz, czb)
    !$acc end host_data
#else
    integer :: i, j, m, n
    real(rp) :: re, im
    n = nz
    call fftw_execute_r2r(pzf, pz, pz)
    !$acc parallel loop collapse(3) default(present) private(re, im)
    do j = 1, nyz
      do i = 1, nxl
        do m = 0, n/2
          re = pz(m+1,i,j)
          if (m == 0 .or. m == n/2) then
            im = 0._rp
          else
            im = pz(n-m+1,i,j)
          end if
          czb(m+1,i,j) = cmplx(re, im, rp)
        end do
      end do
    end do
#endif
  end subroutine fft_z_fwd_c
  !
  ! backward z-transform of czb (imaginary parts of m = 0 and nz/2 must be zero) into pz
  subroutine fft_z_bwd_c(pz)
    real(rp), intent(inout) :: pz(nz, nxl, nyz)
#ifdef _GPU
    integer :: istat
    !$acc host_data use_device(pz, czb)
    istat = cufftExecZ2D(pzb, czb, pz)
    !$acc end host_data
#else
    integer :: i, j, k, m, n
    n = nz
    !$acc parallel loop collapse(3) default(present)
    do j = 1, nyz
      do i = 1, nxl
        do k = 1, n
          m = k-1
          if (m <= n/2) then
            pz(k,i,j) = real(czb(m+1,i,j), rp)
          else
            pz(k,i,j) = aimag(czb(n-m+1,i,j))
          end if
        end do
      end do
    end do
    call fftw_execute_r2r(pzb, pz, pz)
#endif
  end subroutine fft_z_bwd_c
end module mod_fft
