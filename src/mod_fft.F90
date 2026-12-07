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
! The slab Poisson solver uses complex transforms instead (no half-complex layout):
!   fft_x_fwd_c/fft_x_bwd_c : D2Z/Z2D in x between the y-pencil and cxb(nhx, ny, nzl)
!   fft_s_fwd/fft_s_bwd     : in-place Z2Z in z of the complex s-pencil czs(nz, nxs, ny)
! Transforms are unnormalised (normalisation done in the Poisson solver).
!-----------------------------------------------------------------------
module mod_fft
  use, intrinsic :: iso_c_binding
  use mod_types
  use mod_decomp, only: nx, ny, nz, nxl, nyx, nyz, nzl, nhx, nxs, slab
#ifdef _GPU
  use cufft
  use openacc
#endif
  implicit none
  private
  public :: fft_init, fft_finalize, fft_x_fwd, fft_x_bwd, fft_z_fwd, fft_z_bwd, &
            fft_x_fwd_c, fft_x_bwd_c, fft_s_fwd, fft_s_bwd, cxb, czs
  ! complex x-transforms: cxb(m+1, j, k) = c_m, m = 0..nx/2, of the x-line (j, k) (rows padded to nhx;
  ! the padding is zero on the forward side and ignored on the backward side)
  ! complex s-pencil (slab Poisson solver): czs(kz+1, i, j), kz = 0..nz-1, of the x-mode xoffs+i
  complex(rp), allocatable :: cxb(:,:,:), czs(:,:,:)
#ifdef _GPU
  integer :: pxf, pxb, pzf, pzb, psz
  complex(rp), allocatable :: czb(:,:,:)
#else
  include 'fftw3.f03'
  type(c_ptr) :: pxf, pxb, pzf, pzb, pxfc = c_null_ptr, pxbc = c_null_ptr, psf = c_null_ptr, psb = c_null_ptr
#endif
contains
  !
  subroutine fft_init(px, pz)
    real(rp), intent(inout) :: px(nx, nyx, nzl), pz(nz, nxl, nyz)
#ifdef _GPU
    integer :: istat, nb
    integer(acc_handle_kind) :: istream
    call alloc_c()
    allocate(czb(nz/2+1, nxl, nyz))
    !$acc enter data create(czb)
    ! x: contiguous transforms, batch = nyx*nzl (complex rows of length nhx)
    istat = cufftPlanMany(pxf, 1, [nx], [nx], 1, nx, [nhx], 1, nhx, CUFFT_D2Z, nyx*nzl)
    istat = istat + cufftPlanMany(pxb, 1, [nx], [nhx], 1, nhx, [nx], 1, nx, CUFFT_Z2D, nyx*nzl)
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
    if (slab) then
      ! s-pencil: in-place complex transforms in z, batch = nxs*ny
      istat = istat + cufftPlanMany(psz, 1, [nz], [nz], 1, nz, [nz], 1, nz, CUFFT_Z2Z, nxs*ny)
      istat = istat + cufftSetStream(psz, istream)
    end if
    if (istat /= 0) write(*,*) 'stag4dns WARNING: cuFFT plan creation returned ', istat
#else
    call alloc_c()
    ! x: also executed on the y-pencil (slab Poisson solver), hence FFTW_UNALIGNED
    pxf = fftw_plan_many_r2r(1, [nx], nyx*nzl, px, [nx], 1, nx, px, [nx], 1, nx, [FFTW_R2HC], &
                             ior(FFTW_ESTIMATE, FFTW_UNALIGNED))
    pxb = fftw_plan_many_r2r(1, [nx], nyx*nzl, px, [nx], 1, nx, px, [nx], 1, nx, [FFTW_HC2R], &
                             ior(FFTW_ESTIMATE, FFTW_UNALIGNED))
    pzf = fftw_plan_many_r2r(1, [nz], nxl*nyz, pz, [nz], 1, nz, pz, [nz], 1, nz, [FFTW_R2HC], FFTW_ESTIMATE)
    pzb = fftw_plan_many_r2r(1, [nz], nxl*nyz, pz, [nz], 1, nz, pz, [nz], 1, nz, [FFTW_HC2R], FFTW_ESTIMATE)
    if (slab) then
      pxfc = fftw_plan_many_dft_r2c(1, [nx], nyx*nzl, px, [nx], 1, nx, cxb, [nhx], 1, nhx, &
                                    ior(FFTW_ESTIMATE, FFTW_UNALIGNED))
      pxbc = fftw_plan_many_dft_c2r(1, [nx], nyx*nzl, cxb, [nhx], 1, nhx, px, [nx], 1, nx, &
                                    ior(FFTW_ESTIMATE, FFTW_UNALIGNED))
      psf = fftw_plan_many_dft(1, [nz], nxs*ny, czs, [nz], 1, nz, czs, [nz], 1, nz, FFTW_FORWARD, FFTW_ESTIMATE)
      psb = fftw_plan_many_dft(1, [nz], nxs*ny, czs, [nz], 1, nz, czs, [nz], 1, nz, FFTW_BACKWARD, FFTW_ESTIMATE)
    end if
#endif
  end subroutine fft_init
  !
  ! cxb (both builds) and czs (slab), zero (also the padding of the cxb rows)
  subroutine alloc_c()
    if (slab) then
      allocate(cxb(nhx, nyx, nzl), czs(nz, nxs, ny))
    else
      allocate(cxb(nhx, nyx, nzl), czs(1, 1, 1))
    end if
    cxb = 0; czs = 0
    !$acc enter data copyin(cxb, czs)
  end subroutine alloc_c
  !
  subroutine fft_finalize()
#ifdef _GPU
    integer :: istat
    istat = cufftDestroy(pxf); istat = cufftDestroy(pxb)
    istat = cufftDestroy(pzf); istat = cufftDestroy(pzb)
    if (slab) istat = cufftDestroy(psz)
    !$acc exit data delete(czb)
    deallocate(czb)
#else
    call fftw_destroy_plan(pxf); call fftw_destroy_plan(pxb)
    call fftw_destroy_plan(pzf); call fftw_destroy_plan(pzb)
    if (slab) then
      call fftw_destroy_plan(pxfc); call fftw_destroy_plan(pxbc)
      call fftw_destroy_plan(psf);  call fftw_destroy_plan(psb)
    end if
#endif
    !$acc exit data delete(cxb, czs)
    deallocate(cxb, czs)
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
  ! complex x-transforms (slab Poisson solver): px (x-lines of length nx) -> cxb and back.
  ! Z2D/c2r overwrite cxb. Unnormalised.
  subroutine fft_x_fwd_c(px)
    real(rp), intent(inout) :: px(nx, nyx, nzl)
#ifdef _GPU
    integer :: istat
    !$acc host_data use_device(px, cxb)
    istat = cufftExecD2Z(pxf, px, cxb)
    !$acc end host_data
#else
    call fftw_execute_dft_r2c(pxfc, px, cxb)
#endif
  end subroutine fft_x_fwd_c
  !
  subroutine fft_x_bwd_c(px)
    real(rp), intent(inout) :: px(nx, nyx, nzl)
#ifdef _GPU
    integer :: istat
    !$acc host_data use_device(px, cxb)
    istat = cufftExecZ2D(pxb, cxb, px)
    !$acc end host_data
#else
    call fftw_execute_dft_c2r(pxbc, cxb, px)
#endif
  end subroutine fft_x_bwd_c
  !
  ! in-place complex z-transforms of the s-pencil czs (forward: exp(-i...), backward: exp(+i...))
  subroutine fft_s_fwd()
#ifdef _GPU
    integer :: istat
    !$acc host_data use_device(czs)
    istat = cufftExecZ2Z(psz, czs, czs, CUFFT_FORWARD)
    !$acc end host_data
#else
    call fftw_execute_dft(psf, czs, czs)
#endif
  end subroutine fft_s_fwd
  !
  subroutine fft_s_bwd()
#ifdef _GPU
    integer :: istat
    !$acc host_data use_device(czs)
    istat = cufftExecZ2Z(psz, czs, czs, CUFFT_INVERSE)
    !$acc end host_data
#else
    call fftw_execute_dft(psb, czs, czs)
#endif
  end subroutine fft_s_bwd
end module mod_fft
