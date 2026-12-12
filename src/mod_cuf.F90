!-----------------------------------------------------------------------
! CUDA Fortran test kernel (switch mom_cuf in &parallel, build with make ... CUF=1): the whole
! right-hand side of the u-equation (convective and viscous terms, and in the fused mode 1 the
! pressure gradient and the update), as an alternative to the OpenACC kernel of mod_rhs (mom_u.inc).
!
! A block of TX x TY threads (x, y), one point each, steps through kc consecutive z planes ("2.5D"
! tiling). Per plane k the block holds in shared memory
!   su: u of plane k,   i-3..i+3, j-4..j+4   (x and y stencils of u, y-band operator lyu)
!   sv: v of plane k,   i-1..i+2, j-2..j+1   -> sg: v interpolated in x at the y-faces (once per face)
!   sw: w of plane k+1, i-1..i+2             (w interpolated in x at z-face k+1)
!   sp: p of plane k,   i-1..i+2             (pressure gradient, mode 1)
! and each thread keeps u(i,j,k-3..k+3) and the x-interpolated w at the z-faces k-2..k+1 in registers.
! Software pipelining: the global loads of plane k+1 (into registers q*) are issued before the
! computation of plane k and stored into shared memory at the start of the next plane, so that their
! latency overlaps the arithmetic. Each thread loads fixed tile entries with indices computed once;
! global indices beyond the arrays are clamped (those entries are used only by threads outside the
! domain, whose results are not stored).
! The arithmetic is that of mom_u_c.inc and mom_u_v.inc (same order of operations).
!
! scal_kernel (switch scal_cuf): the scalar right-hand side of scalar_rhs (mod_scalar, scal_rhs.inc),
! modes 0 and 1, with the same tiling: shared memory holds s of plane k (i-3..i+3, j-4..j+4), u of
! plane k (i-2..i+1, row j) and v of plane k (column i, j-2..j+1); s(k-3..k+3) and w(k-2..k+1) of the
! thread's point are kept in registers.
!
! mom_v_kernel, mom_w_kernel (also switch mom_cuf, equations chosen with mom_cuf_eqs): the v- and
! w-equations (mom_v_c.inc + mom_v_v.inc, mom_w_c.inc + mom_w_v.inc) with the same tiling.
!   v: shared v of plane k (i-3..i+3, j-4..j+4), u of plane k (i-2..i+1, j-1..j+2) -> hc*u interpolated
!      in y at the x-faces (once per face), w of plane k+1 (column i, j-1..j+2) -> hc*w interpolated in
!      y at z-face k+1 (rolling registers for the faces k-2..k+1), p of plane k (column i, j-4..j+4,
!      mode 1); v(k-3..k+3) in registers.
!   w: shared w of plane k (i-3..i+3, j-4..j+4), u interpolated in z at the x-faces i-2..i+1 and
!      v interpolated in z at the y-faces j-2..j+1 (computed from u, v of the planes k-1..k+2 kept
!      in registers by the threads that load them; the halo faces of su and sv share one register set,
!      at most one halo face per thread); w(k-3..k+3) in registers, p(k-1..k+2) of each thread in a
!      shared-memory ring (fewer registers: 128 at most, launch bound)
!
! div_kernel, corr_kernel (switch proj_cuf): divergence of u* and the velocity correction of the
! incremental projection (mod_rhs: divergence, correct_vel and the update p = p + phi), same tiling.
!   div:  shared u of plane k (i-2..i+1, row j), v of plane k (column i, j-4..j+4); w(k-2..k+1) in
!         registers. d = div(u*)*fac (as divergence in mod_rhs).
!   corr: shared phi of plane k (i-1..i+2, j-4..j+4); phi(k-1..k+2) of the thread's column in registers.
!         phi is read from py (the Poisson solution, interior) and from ru (its x/z halos and y ghost
!         rows, after the halo exchange): ru only needs its boundary layers copied from py before the
!         exchange. u, v, w corrected, p = p + py (as correct_vel and the loop of project_incremental).
!-----------------------------------------------------------------------
module mod_cuf
#ifdef _CUF
  use cudafor
  use mod_types, only: rp, ng, nbmax, a1, a3, b1, b3, l0, l1, l2, l3
  implicit none
  private
  public :: mom_u_cuf, mom_v_cuf, mom_w_cuf, scal_cuf_run, div_cuf, corr_cuf
  ! tile TX x TY (TX >= 6, TY >= 2*HY); HY: y-halo of u (the y-band operator, nbmax >= 3)
  ! (TX*TY = 512 = the launch bound of mom_u_kernel: at most 128 registers per thread)
  integer, parameter :: TX = 32, TY = 16, HY = nbmax
  logical :: launched = .false., slaunched = .false., vlaunched = .false., wlaunched = .false.
  logical :: dlaunched = .false., claunched = .false.
contains
  !
  attributes(global) launch_bounds(512, 1) subroutine mom_u_kernel(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, &
      nxl, ny, nzl, jlo, jhi, kc, mode, idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc, mode
    real(rp), value :: idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx
    real(rp), device, intent(in)    :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: ru(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: ruo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: hc(jlo:jhi), lyu(-nbmax:nbmax, 1:ny), lyu_bc(2, 1:ny)
    real(rp), shared :: su(-2:TX+3, 1-HY:TY+HY), sv(0:TX+2, -1:TY+1), sg(1:TX, -1:TY+1)
    real(rp), shared :: sw(0:TX+2, 1:TY), sp(0:TX+2, 1:TY), sl(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m
    integer  :: ga1, ga2, gb1, gb2, gc1, gc2, gd1, gd2, ge
    logical  :: act, fused, xu2, yu2, xv2, yv2
    real(rp) :: qu1, qu2, qu3, qu4, qv1, qv2, qv3, qv4, qw1, qw2, qp1, qp2, qn, qo, ro
    real(rp) :: um3, um2, um1, u0, up1, up2, up3, wm2, wm1, w0, wp1, hcj, vbj
    real(rp) :: fm3, fm1, fp1, fp3, cx, cy, cz, cnv, vl, lap, rn
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    fused = (mode == 1)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries loaded by this thread: su (ti-3, tj-HY) [+TX if xu2] x [+TY if yu2],
    ! sv (ti-1, tj-2) [+TX if xv2] x [+TY if yv2], sw and sp (ti-1, tj) [+TX if xv2]
    xu2 = (ti-3+TX <= TX+3); yu2 = (tj-HY+TY <= TY+HY)
    xv2 = (ti-1+TX <= TX+2); yv2 = (tj-2+TY <= TY+1)
    ga1 = min(i0+ti-3, nxl+ng); ga2 = min(i0+ti-3+TX, nxl+ng)
    gb1 = min(j0+tj-HY, jhi);   gb2 = min(j0+tj-HY+TY, jhi)
    gc1 = min(i0+ti-1, nxl+ng); gc2 = min(i0+ti-1+TX, nxl+ng)
    gd1 = min(j0+tj-2, jhi);    gd2 = min(j0+tj-2+TY, jhi)
    ge  = min(j0+tj, jhi)
    qu2 = 0; qu3 = 0; qu4 = 0; qv2 = 0; qv3 = 0; qv4 = 0; qw2 = 0; qp1 = 0; qp2 = 0; qo = 0
    ! y-operator of the tile rows (in shared memory), wall term
    if (ti <= 2*nbmax+1) sl(ti-1-nbmax, tj) = lyu(ti-1-nbmax, jc)
    hcj = hc(jc)
    vbj = lyu_bc(1,jc)*uwb + lyu_bc(2,jc)*uwt
    ! registers before plane ks: u(ks-3..ks+2), x-interpolated w at the z-faces ks-2..ks
    um3 = 0; wm2 = 0
    um2 = u(ic,jc,ks-3); um1 = u(ic,jc,ks-2); u0 = u(ic,jc,ks-1)
    up1 = u(ic,jc,ks);   up2 = u(ic,jc,ks+1); up3 = u(ic,jc,ks+2)
    wm1 = b1*(w(ic,jc,ks-2)+w(ic+1,jc,ks-2)) - b3*(w(ic-1,jc,ks-2)+w(ic+2,jc,ks-2))
    w0  = b1*(w(ic,jc,ks-1)+w(ic+1,jc,ks-1)) - b3*(w(ic-1,jc,ks-1)+w(ic+2,jc,ks-1))
    wp1 = b1*(w(ic,jc,ks  )+w(ic+1,jc,ks  )) - b3*(w(ic-1,jc,ks  )+w(ic+2,jc,ks  ))
    ! loads of plane ks
    qn = u(ic,jc,ks+3)
    qu1 = u(ga1,gb1,ks)
    if (xu2) qu2 = u(ga2,gb1,ks)
    if (yu2) qu3 = u(ga1,gb2,ks)
    if (xu2 .and. yu2) qu4 = u(ga2,gb2,ks)
    qv1 = v(gc1,gd1,ks)
    if (xv2) qv2 = v(gc2,gd1,ks)
    if (yv2) qv3 = v(gc1,gd2,ks)
    if (xv2 .and. yv2) qv4 = v(gc2,gd2,ks)
    qw1 = w(gc1,ge,ks+1)
    if (xv2) qw2 = w(gc2,ge,ks+1)
    if (fused) then
      qp1 = p(gc1,ge,ks)
      if (xv2) qp2 = p(gc2,ge,ks)
      qo = ruo(ic,jc,ks)
    end if
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      su(ti-3,tj-HY) = qu1
      if (xu2) su(ti-3+TX,tj-HY) = qu2
      if (yu2) su(ti-3,tj-HY+TY) = qu3
      if (xu2 .and. yu2) su(ti-3+TX,tj-HY+TY) = qu4
      sv(ti-1,tj-2) = qv1
      if (xv2) sv(ti-1+TX,tj-2) = qv2
      if (yv2) sv(ti-1,tj-2+TY) = qv3
      if (xv2 .and. yv2) sv(ti-1+TX,tj-2+TY) = qv4
      sw(ti-1,tj) = qw1
      if (xv2) sw(ti-1+TX,tj) = qw2
      sp(ti-1,tj) = qp1
      if (xv2) sp(ti-1+TX,tj) = qp2
      um3 = um2; um2 = um1; um1 = u0; u0 = up1; up1 = up2; up2 = up3; up3 = qn
      ro = qo
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qn = u(ic,jc,k+4)
        qu1 = u(ga1,gb1,k+1)
        if (xu2) qu2 = u(ga2,gb1,k+1)
        if (yu2) qu3 = u(ga1,gb2,k+1)
        if (xu2 .and. yu2) qu4 = u(ga2,gb2,k+1)
        qv1 = v(gc1,gd1,k+1)
        if (xv2) qv2 = v(gc2,gd1,k+1)
        if (yv2) qv3 = v(gc1,gd2,k+1)
        if (xv2 .and. yv2) qv4 = v(gc2,gd2,k+1)
        qw1 = w(gc1,ge,k+2)
        if (xv2) qw2 = w(gc2,ge,k+2)
        if (fused) then
          qp1 = p(gc1,ge,k+1)
          if (xv2) qp2 = p(gc2,ge,k+1)
          qo = ruo(ic,jc,k+1)
        end if
      end if
      ! v interpolated in x at the y-faces of the tile (each face once)
      sg(ti,tj-2) = b1*(sv(ti,tj-2)+sv(ti+1,tj-2)) - b3*(sv(ti-1,tj-2)+sv(ti+2,tj-2))
      if (yv2) sg(ti,tj-2+TY) = b1*(sv(ti,tj-2+TY)+sv(ti+1,tj-2+TY)) - b3*(sv(ti-1,tj-2+TY)+sv(ti+2,tj-2+TY))
      call syncthreads()
      ! ---------------- plane k
      wm2 = wm1; wm1 = w0; w0 = wp1
      wp1 = b1*(sw(ti,tj)+sw(ti+1,tj)) - b3*(sw(ti-1,tj)+sw(ti+2,tj))
      ! --- convective term, x
      fm3 = b1*(su(ti-2,tj)+su(ti-1,tj)) - b3*(su(ti-3,tj)+su(ti  ,tj))
      fm1 = b1*(su(ti-1,tj)+su(ti  ,tj)) - b3*(su(ti-2,tj)+su(ti+1,tj))
      fp1 = b1*(su(ti  ,tj)+su(ti+1,tj)) - b3*(su(ti-1,tj)+su(ti+2,tj))
      fp3 = b1*(su(ti+1,tj)+su(ti+2,tj)) - b3*(su(ti  ,tj)+su(ti+3,tj))
      cx = a1*(fp1*(u0+su(ti+1,tj)) - fm1*(su(ti-1,tj)+u0)) &
         - a3*(fp3*(u0+su(ti+3,tj)) - fm3*(su(ti-3,tj)+u0))
      cx = 0.5_rp*cx*idx
      ! --- y
      fm3 = sg(ti,tj-2); fm1 = sg(ti,tj-1); fp1 = sg(ti,tj); fp3 = sg(ti,tj+1)
      cy = a1*(fp1*(u0+su(ti,tj+1)) - fm1*(su(ti,tj-1)+u0)) &
         - a3*(fp3*(u0+su(ti,tj+3)) - fm3*(su(ti,tj-3)+u0))
      cy = 0.5_rp*cy/hcj
      ! --- z
      cz = a1*(w0*(u0+up1) - wm1*(um1+u0)) - a3*(wp1*(u0+up3) - wm2*(um3+u0))
      cz = 0.5_rp*cz*idz
      cnv = cx+cy+cz
      ! --- viscous
      vl = 0._rp
      do m = -nbmax, nbmax
        vl = vl + sl(m,tj)*su(ti,tj+m)
      end do
      lap = (l0*u0 + l1*(su(ti+1,tj)+su(ti-1,tj)) + l2*(su(ti+2,tj)+su(ti-2,tj)) &
             + l3*(su(ti+3,tj)+su(ti-3,tj)))*idx2 &
          + (l0*u0 + l1*(up1+um1) + l2*(up2+um2) + l3*(up3+um3))*idz2 + yvis*(vl + vbj)
      rn = -cnv + nu*lap + fx
      if (act) then
        if (fused) then
          ru(i,j,k) = u0 + gdt*rn + zdt*ro + cexp*vl + ctot*vbj &
                    - pgx*(a1*(sp(ti+1,tj)-sp(ti,tj)) - a3*(sp(ti+2,tj)-sp(ti-1,tj)))
          ruo(i,j,k) = rn
        else
          ru(i,j,k) = rn
        end if
      end if
    end do
  end subroutine mom_u_kernel
  !
  ! launch on the stream of the synchronous OpenACC constructs (ordered with the OpenACC kernels);
  ! called inside !$acc host_data use_device(u, v, w, p, ru, ruo, hc, lyu, lyu_bc)
  subroutine mom_u_cuf(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl, ny, nzl, jlo, jhi, kchunk, mode, &
                       idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, mode
    real(rp), intent(in) :: idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: ru(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), ruo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: hc(jlo:jhi), lyu(-nbmax:nbmax, 1:ny), lyu_bc(2, 1:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call mom_u_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl, ny, nzl, jlo, jhi, &
      kc, mode, idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    if (.not. launched) then
      launched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'mom_u_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine mom_u_cuf
  !
  attributes(global) launch_bounds(512, 1) subroutine mom_v_kernel(u, v, w, p, rv, rvo, hc, hf, lyv, gpt, &
      nxl, ny, nzl, jlo, jhi, kc, mode, idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pfac)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc, mode
    real(rp), value :: idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pfac
    real(rp), device, intent(in)    :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rv(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rvo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: hc(jlo:jhi), hf(jlo:jhi), lyv(-nbmax:nbmax, 0:ny), gpt(-nbmax:nbmax, 0:ny)
    real(rp), shared :: sv(-2:TX+3, 1-HY:TY+HY), su(-1:TX+1, 0:TY+2), sg(-1:TX+1, 1:TY), sw(1:TX, 0:TY+2)
    real(rp), shared :: sp(1:TX, 1-HY:TY+HY), sl(-nbmax:nbmax, 1:TY), sq(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m
    integer  :: ga1, ga2, gb1, gb2, gf1, gf2, gh1, gh2, gi
    logical  :: act, fused, xa2, ya2, xu2, yu2
    real(rp) :: qa1, qa2, qa3, qa4, qu1, qu2, qu3, qu4, qw1, qw2, qp1, qp2, qn, qo, ro
    real(rp) :: vm3, vm2, vm1, v0, vp1, vp2, vp3, zm2, zm1, z0, zp1, hcm1, hc0, hcp1, hcp2, hfj
    real(rp) :: fm3, fm1, fp1, fp3, cx, cy, cz, cnv, vl, lap, rn, gp
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny-1)                       ! v-points j = 1..ny-1
    fused = (mode == 1)
    ic = min(i, nxl); jc = min(j, ny-1)
    ! tile entries loaded by this thread: sv (ti-3, tj-HY) [+TX if xa2] x [+TY if ya2],
    ! su (ti-2, tj-1) [+TX if xu2] x [+TY if yu2], sw (ti, tj-1) [+TY if yu2], sp (ti, tj-HY) [+TY if ya2]
    xa2 = (ti-3+TX <= TX+3); ya2 = (tj-HY+TY <= TY+HY)
    xu2 = (ti-2+TX <= TX+1); yu2 = (tj-1+TY <= TY+2)
    ga1 = min(i0+ti-3, nxl+ng); ga2 = min(i0+ti-3+TX, nxl+ng)
    gb1 = min(j0+tj-HY, jhi);   gb2 = min(j0+tj-HY+TY, jhi)
    gf1 = min(i0+ti-2, nxl+ng); gf2 = min(i0+ti-2+TX, nxl+ng)
    gh1 = min(j0+tj-1, jhi);    gh2 = min(j0+tj-1+TY, jhi)
    gi  = min(i0+ti, nxl+ng)
    qa2 = 0; qa3 = 0; qa4 = 0; qu2 = 0; qu3 = 0; qu4 = 0; qw2 = 0; qp1 = 0; qp2 = 0; qo = 0
    ! y-operators of the tile rows (in shared memory), metric factors of the thread's row
    if (ti <= 2*nbmax+1) then
      sl(ti-1-nbmax, tj) = lyv(ti-1-nbmax, jc)
      if (fused) sq(ti-1-nbmax, tj) = gpt(ti-1-nbmax, jc)
    end if
    hcm1 = hc(jc-1); hc0 = hc(jc); hcp1 = hc(jc+1); hcp2 = hc(jc+2); hfj = hf(jc)
    ! registers before plane ks: v(ks-3..ks+2), y-interpolated hc*w at the z-faces ks-2..ks
    vm3 = 0; zm2 = 0
    vm2 = v(ic,jc,ks-3); vm1 = v(ic,jc,ks-2); v0 = v(ic,jc,ks-1)
    vp1 = v(ic,jc,ks);   vp2 = v(ic,jc,ks+1); vp3 = v(ic,jc,ks+2)
    zm1 = b1*(hc0*w(ic,jc,ks-2)+hcp1*w(ic,jc+1,ks-2)) - b3*(hcm1*w(ic,jc-1,ks-2)+hcp2*w(ic,jc+2,ks-2))
    z0  = b1*(hc0*w(ic,jc,ks-1)+hcp1*w(ic,jc+1,ks-1)) - b3*(hcm1*w(ic,jc-1,ks-1)+hcp2*w(ic,jc+2,ks-1))
    zp1 = b1*(hc0*w(ic,jc,ks  )+hcp1*w(ic,jc+1,ks  )) - b3*(hcm1*w(ic,jc-1,ks  )+hcp2*w(ic,jc+2,ks  ))
    ! loads of plane ks
    qn = v(ic,jc,ks+3)
    qa1 = v(ga1,gb1,ks)
    if (xa2) qa2 = v(ga2,gb1,ks)
    if (ya2) qa3 = v(ga1,gb2,ks)
    if (xa2 .and. ya2) qa4 = v(ga2,gb2,ks)
    qu1 = u(gf1,gh1,ks)
    if (xu2) qu2 = u(gf2,gh1,ks)
    if (yu2) qu3 = u(gf1,gh2,ks)
    if (xu2 .and. yu2) qu4 = u(gf2,gh2,ks)
    qw1 = w(gi,gh1,ks+1)
    if (yu2) qw2 = w(gi,gh2,ks+1)
    if (fused) then
      qp1 = p(gi,gb1,ks)
      if (ya2) qp2 = p(gi,gb2,ks)
      qo = rvo(ic,jc,ks)
    end if
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      sv(ti-3,tj-HY) = qa1
      if (xa2) sv(ti-3+TX,tj-HY) = qa2
      if (ya2) sv(ti-3,tj-HY+TY) = qa3
      if (xa2 .and. ya2) sv(ti-3+TX,tj-HY+TY) = qa4
      su(ti-2,tj-1) = qu1
      if (xu2) su(ti-2+TX,tj-1) = qu2
      if (yu2) su(ti-2,tj-1+TY) = qu3
      if (xu2 .and. yu2) su(ti-2+TX,tj-1+TY) = qu4
      sw(ti,tj-1) = qw1
      if (yu2) sw(ti,tj-1+TY) = qw2
      sp(ti,tj-HY) = qp1
      if (ya2) sp(ti,tj-HY+TY) = qp2
      vm3 = vm2; vm2 = vm1; vm1 = v0; v0 = vp1; vp1 = vp2; vp2 = vp3; vp3 = qn
      ro = qo
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qn = v(ic,jc,k+4)
        qa1 = v(ga1,gb1,k+1)
        if (xa2) qa2 = v(ga2,gb1,k+1)
        if (ya2) qa3 = v(ga1,gb2,k+1)
        if (xa2 .and. ya2) qa4 = v(ga2,gb2,k+1)
        qu1 = u(gf1,gh1,k+1)
        if (xu2) qu2 = u(gf2,gh1,k+1)
        if (yu2) qu3 = u(gf1,gh2,k+1)
        if (xu2 .and. yu2) qu4 = u(gf2,gh2,k+1)
        qw1 = w(gi,gh1,k+2)
        if (yu2) qw2 = w(gi,gh2,k+2)
        if (fused) then
          qp1 = p(gi,gb1,k+1)
          if (ya2) qp2 = p(gi,gb2,k+1)
          qo = rvo(ic,jc,k+1)
        end if
      end if
      ! hc*u interpolated in y at the x-faces of the thread's row (each face once)
      sg(ti-2,tj) = b1*(hc0*su(ti-2,tj)+hcp1*su(ti-2,tj+1)) - b3*(hcm1*su(ti-2,tj-1)+hcp2*su(ti-2,tj+2))
      if (xu2) sg(ti-2+TX,tj) = b1*(hc0*su(ti-2+TX,tj)+hcp1*su(ti-2+TX,tj+1)) &
                              - b3*(hcm1*su(ti-2+TX,tj-1)+hcp2*su(ti-2+TX,tj+2))
      ! hc*w interpolated in y at z-face k+1
      zm2 = zm1; zm1 = z0; z0 = zp1
      zp1 = b1*(hc0*sw(ti,tj)+hcp1*sw(ti,tj+1)) - b3*(hcm1*sw(ti,tj-1)+hcp2*sw(ti,tj+2))
      call syncthreads()
      ! ---------------- plane k
      ! --- convective term, x
      fm3 = sg(ti-2,tj); fm1 = sg(ti-1,tj); fp1 = sg(ti,tj); fp3 = sg(ti+1,tj)
      cx = a1*(fp1*(v0+sv(ti+1,tj)) - fm1*(sv(ti-1,tj)+v0)) &
         - a3*(fp3*(v0+sv(ti+3,tj)) - fm3*(sv(ti-3,tj)+v0))
      cx = 0.5_rp*cx*idx/hfj
      ! --- y
      fm3 = b1*(sv(ti,tj-2)+sv(ti,tj-1)) - b3*(sv(ti,tj-3)+v0)
      fm1 = b1*(sv(ti,tj-1)+v0) - b3*(sv(ti,tj-2)+sv(ti,tj+1))
      fp1 = b1*(v0+sv(ti,tj+1)) - b3*(sv(ti,tj-1)+sv(ti,tj+2))
      fp3 = b1*(sv(ti,tj+1)+sv(ti,tj+2)) - b3*(v0+sv(ti,tj+3))
      cy = a1*(fp1*(v0+sv(ti,tj+1)) - fm1*(sv(ti,tj-1)+v0)) &
         - a3*(fp3*(v0+sv(ti,tj+3)) - fm3*(sv(ti,tj-3)+v0))
      cy = 0.5_rp*cy/hfj
      ! --- z
      cz = a1*(z0*(v0+vp1) - zm1*(vm1+v0)) - a3*(zp1*(v0+vp3) - zm2*(vm3+v0))
      cz = 0.5_rp*cz*idz/hfj
      cnv = cx+cy+cz
      ! --- viscous
      vl = 0._rp
      do m = -nbmax, nbmax
        vl = vl + sl(m,tj)*sv(ti,tj+m)
      end do
      lap = (l0*v0 + l1*(sv(ti+1,tj)+sv(ti-1,tj)) + l2*(sv(ti+2,tj)+sv(ti-2,tj)) &
             + l3*(sv(ti+3,tj)+sv(ti-3,tj)))*idx2 &
          + (l0*v0 + l1*(vp1+vm1) + l2*(vp2+vm2) + l3*(vp3+vm3))*idz2 + yvis*vl
      rn = -cnv + nu*lap
      if (act) then
        if (fused) then
          gp = 0._rp
          do m = -nbmax, nbmax
            gp = gp + sq(m,tj)*sp(ti,tj+m)
          end do
          rv(i,j,k) = v0 + gdt*rn + zdt*ro + cexp*vl - pfac*gp
          rvo(i,j,k) = rn
        else
          rv(i,j,k) = rn
        end if
      end if
    end do
  end subroutine mom_v_kernel
  !
  attributes(global) launch_bounds(512, 1) subroutine mom_w_kernel(u, v, w, p, rw, rwo, hc, lyu, &
      nxl, ny, nzl, jlo, jhi, kc, mode, idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pgz)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc, mode
    real(rp), value :: idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pgz
    real(rp), device, intent(in)    :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rw(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rwo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: hc(jlo:jhi), lyu(-nbmax:nbmax, 1:ny)
    real(rp), shared :: sw(-2:TX+3, 1-HY:TY+HY), su(-1:TX+1, 1:TY), sv(1:TX, -1:TY+1), sl(-nbmax:nbmax, 1:TY)
    real(rp), shared :: sp(1:TX, 1:TY, 0:3)     ! p(i,j,k-1..k+2) of each thread (ring over k, mode 1)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m, l, hk, ex, ey
    integer  :: ga1, ga2, gb1, gb2, gf1, gi, gd1, ge, gxh, gyh
    logical  :: act, fused, xa2, ya2
    real(rp) :: qa1, qa2, qa3, qa4, qu1, qv1, qh, qn, qp, qo, ro
    real(rp) :: wm3, wm2, wm1, w0, wp1, wp2, wp3, hcj
    real(rp) :: u1m, u10, u1p, u1q, v1m, v10, v1p, v1q, h1m, h10, h1p, h1q
    real(rp) :: fm3, fm1, fp1, fp3, cx, cy, cz, cnv, vl, lap, rn
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    fused = (mode == 1)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries of this thread: sw (ti-3, tj-HY) [+TX if xa2] x [+TY if ya2];
    ! su (ti-2, tj) and sv (ti, tj-2) from u, v of the planes k-1..k+2 in registers; the rest of su and sv
    ! (hk = 1: sv rows TY-1..TY+1, threads tj <= 3; hk = 2: su columns TX-1..TX+1, the next 3*TY threads)
    ! with one more register set (ex, ey: its entry; not hx, hy: Fortran names are case-insensitive and HY is the tile halo)
    xa2 = (ti-3+TX <= TX+3); ya2 = (tj-HY+TY <= TY+HY)
    ga1 = min(i0+ti-3, nxl+ng); ga2 = min(i0+ti-3+TX, nxl+ng)
    gb1 = min(j0+tj-HY, jhi);   gb2 = min(j0+tj-HY+TY, jhi)
    gf1 = min(i0+ti-2, nxl+ng)
    gd1 = min(j0+tj-2, jhi)
    gi  = min(i0+ti, nxl+ng);   ge  = min(j0+tj, jhi)
    l = ti + (tj-1)*TX
    hk = 0; ex = 1; ey = 1; gxh = gi; gyh = ge
    if (l <= 3*TX) then
      hk = 1; ex = ti; ey = tj-2+TY; gxh = gi; gyh = min(j0+ey, jhi)
    else if (l <= 3*TX+3*TY) then
      hk = 2; ex = TX-1 + (l-3*TX-1)/TY; ey = mod(l-3*TX-1, TY) + 1
      gxh = min(i0+ex, nxl+ng); gyh = min(j0+ey, jhi)
    end if
    qa2 = 0; qa3 = 0; qa4 = 0; qh = 0; qp = 0; qo = 0
    h10 = 0; h1p = 0; h1q = 0
    if (ti <= 2*nbmax+1) sl(ti-1-nbmax, tj) = lyu(ti-1-nbmax, jc)
    hcj = hc(jc)
    ! registers before plane ks: w(ks-3..ks+2); u, v of the planes ks-1..ks+1; p(ks-1..ks+1) into sp
    wm3 = 0
    wm2 = w(ic,jc,ks-3); wm1 = w(ic,jc,ks-2); w0 = w(ic,jc,ks-1)
    wp1 = w(ic,jc,ks);   wp2 = w(ic,jc,ks+1); wp3 = w(ic,jc,ks+2)
    u10 = u(gf1,ge,ks-1); u1p = u(gf1,ge,ks); u1q = u(gf1,ge,ks+1)
    v10 = v(gi,gd1,ks-1); v1p = v(gi,gd1,ks); v1q = v(gi,gd1,ks+1)
    if (hk == 1) then
      h10 = v(gxh,gyh,ks-1); h1p = v(gxh,gyh,ks); h1q = v(gxh,gyh,ks+1)
    else if (hk == 2) then
      h10 = u(gxh,gyh,ks-1); h1p = u(gxh,gyh,ks); h1q = u(gxh,gyh,ks+1)
    end if
    if (fused) then
      sp(ti,tj,iand(ks-1,3)) = p(ic,jc,ks-1); sp(ti,tj,iand(ks,3)) = p(ic,jc,ks)
      sp(ti,tj,iand(ks+1,3)) = p(ic,jc,ks+1)
    end if
    ! loads for plane ks
    qn = w(ic,jc,ks+3)
    qa1 = w(ga1,gb1,ks)
    if (xa2) qa2 = w(ga2,gb1,ks)
    if (ya2) qa3 = w(ga1,gb2,ks)
    if (xa2 .and. ya2) qa4 = w(ga2,gb2,ks)
    qu1 = u(gf1,ge,ks+2)
    qv1 = v(gi,gd1,ks+2)
    if (hk == 1) then
      qh = v(gxh,gyh,ks+2)
    else if (hk == 2) then
      qh = u(gxh,gyh,ks+2)
    end if
    if (fused) then
      qp = p(ic,jc,ks+2)
      qo = rwo(ic,jc,ks)
    end if
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      sw(ti-3,tj-HY) = qa1
      if (xa2) sw(ti-3+TX,tj-HY) = qa2
      if (ya2) sw(ti-3,tj-HY+TY) = qa3
      if (xa2 .and. ya2) sw(ti-3+TX,tj-HY+TY) = qa4
      ! u, v of the planes k-1..k+2; interpolated in z at the x-faces / y-faces (each face once)
      u1m = u10; u10 = u1p; u1p = u1q; u1q = qu1
      su(ti-2,tj) = b1*(u10+u1p) - b3*(u1m+u1q)
      v1m = v10; v10 = v1p; v1p = v1q; v1q = qv1
      sv(ti,tj-2) = b1*(v10+v1p) - b3*(v1m+v1q)
      if (hk > 0) then
        h1m = h10; h10 = h1p; h1p = h1q; h1q = qh
        if (hk == 1) then
          sv(ex,ey) = b1*(h10+h1p) - b3*(h1m+h1q)
        else
          su(ex,ey) = b1*(h10+h1p) - b3*(h1m+h1q)
        end if
      end if
      wm3 = wm2; wm2 = wm1; wm1 = w0; w0 = wp1; wp1 = wp2; wp2 = wp3; wp3 = qn
      if (fused) sp(ti,tj,iand(k+2,3)) = qp      ! (the slot of k-2, no longer used by this thread)
      ro = qo
      call syncthreads()
      ! issue the loads for plane k+1 (used in the next pass)
      if (k < ke) then
        qn = w(ic,jc,k+4)
        qa1 = w(ga1,gb1,k+1)
        if (xa2) qa2 = w(ga2,gb1,k+1)
        if (ya2) qa3 = w(ga1,gb2,k+1)
        if (xa2 .and. ya2) qa4 = w(ga2,gb2,k+1)
        qu1 = u(gf1,ge,k+3)
        qv1 = v(gi,gd1,k+3)
        if (hk == 1) then
          qh = v(gxh,gyh,k+3)
        else if (hk == 2) then
          qh = u(gxh,gyh,k+3)
        end if
        if (fused) then
          qp = p(ic,jc,k+3)
          qo = rwo(ic,jc,k+1)
        end if
      end if
      ! ---------------- plane k
      ! --- convective term, x
      fm3 = su(ti-2,tj); fm1 = su(ti-1,tj); fp1 = su(ti,tj); fp3 = su(ti+1,tj)
      cx = a1*(fp1*(w0+sw(ti+1,tj)) - fm1*(sw(ti-1,tj)+w0)) &
         - a3*(fp3*(w0+sw(ti+3,tj)) - fm3*(sw(ti-3,tj)+w0))
      cx = 0.5_rp*cx*idx
      ! --- y
      fm3 = sv(ti,tj-2); fm1 = sv(ti,tj-1); fp1 = sv(ti,tj); fp3 = sv(ti,tj+1)
      cy = a1*(fp1*(w0+sw(ti,tj+1)) - fm1*(sw(ti,tj-1)+w0)) &
         - a3*(fp3*(w0+sw(ti,tj+3)) - fm3*(sw(ti,tj-3)+w0))
      cy = 0.5_rp*cy/hcj
      ! --- z
      fm3 = b1*(wm2+wm1) - b3*(wm3+w0)
      fm1 = b1*(wm1+w0) - b3*(wm2+wp1)
      fp1 = b1*(w0+wp1) - b3*(wm1+wp2)
      fp3 = b1*(wp1+wp2) - b3*(w0+wp3)
      cz = a1*(fp1*(w0+wp1) - fm1*(wm1+w0)) - a3*(fp3*(w0+wp3) - fm3*(wm3+w0))
      cz = 0.5_rp*cz*idz
      cnv = cx+cy+cz
      ! --- viscous
      vl = 0._rp
      do m = -nbmax, nbmax
        vl = vl + sl(m,tj)*sw(ti,tj+m)
      end do
      lap = (l0*w0 + l1*(sw(ti+1,tj)+sw(ti-1,tj)) + l2*(sw(ti+2,tj)+sw(ti-2,tj)) &
             + l3*(sw(ti+3,tj)+sw(ti-3,tj)))*idx2 &
          + (l0*w0 + l1*(wp1+wm1) + l2*(wp2+wm2) + l3*(wp3+wm3))*idz2 + yvis*vl
      rn = -cnv + nu*lap
      if (act) then
        if (fused) then
          rw(i,j,k) = w0 + gdt*rn + zdt*ro + cexp*vl &
                    - pgz*(a1*(sp(ti,tj,iand(k+1,3))-sp(ti,tj,iand(k,3))) &
                         - a3*(sp(ti,tj,iand(k+2,3))-sp(ti,tj,iand(k-1,3))))
          rwo(i,j,k) = rn
        else
          rw(i,j,k) = rn
        end if
      end if
    end do
  end subroutine mom_w_kernel
  !
  ! launch on the stream of the synchronous OpenACC constructs;
  ! called inside !$acc host_data use_device(u, v, w, p, rv, rvo, hc, hf, lyv, gpt)
  subroutine mom_v_cuf(u, v, w, p, rv, rvo, hc, hf, lyv, gpt, nxl, ny, nzl, jlo, jhi, kchunk, mode, &
                       idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pfac)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, mode
    real(rp), intent(in) :: idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pfac
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: rv(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rvo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: hc(jlo:jhi), hf(jlo:jhi), lyv(-nbmax:nbmax, 0:ny), gpt(-nbmax:nbmax, 0:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny-1+TY-1)/TY, (nzl+kc-1)/kc)
    call mom_v_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, rv, rvo, hc, hf, lyv, gpt, nxl, ny, nzl, jlo, jhi, &
      kc, mode, idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pfac)
    if (.not. vlaunched) then
      vlaunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'mom_v_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine mom_v_cuf
  !
  ! called inside !$acc host_data use_device(u, v, w, p, rw, rwo, hc, lyu)
  subroutine mom_w_cuf(u, v, w, p, rw, rwo, hc, lyu, nxl, ny, nzl, jlo, jhi, kchunk, mode, &
                       idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pgz)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, mode
    real(rp), intent(in) :: idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pgz
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: rw(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rwo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: hc(jlo:jhi), lyu(-nbmax:nbmax, 1:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call mom_w_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, rw, rwo, hc, lyu, nxl, ny, nzl, jlo, jhi, &
      kc, mode, idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pgz)
    if (.not. wlaunched) then
      wlaunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'mom_w_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine mom_w_cuf
  !
  attributes(global) launch_bounds(512, 1) subroutine scal_kernel(u, v, w, s, rs, rso, hc, tab, tabbc, &
      nxl, ny, nzl, jlo, jhi, kc, mode, idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc, mode
    real(rp), value :: idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot
    real(rp), device, intent(in)    :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: hc(jlo:jhi), tab(-nbmax:nbmax, 1:ny), tabbc(2, 1:ny)
    real(rp), shared :: ss(-2:TX+3, 1-HY:TY+HY), su(-1:TX+1, 1:TY), sv(1:TX, -1:TY+1), sl(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m
    integer  :: ga1, ga2, gb1, gb2, gf1, gf2, gi, gd1, gd2, ge
    logical  :: act, fused, xs2, ys2, xu2, yv2
    real(rp) :: qs1, qs2, qs3, qs4, qu1, qu2, qv1, qv2, qw, qn, qo, ro
    real(rp) :: sm3, sm2, sm1, s0, sp1, sp2, sp3, wm2, wm1, w0, wp1, hcj, vbj
    real(rp) :: cx, cy, cz, vl, lap, uc, rn, a, t, q
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    fused = (mode == 1)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries loaded by this thread: ss (ti-3, tj-HY) [+TX if xs2] x [+TY if ys2],
    ! su (ti-2, tj) [+TX if xu2], sv (ti, tj-2) [+TY if yv2]
    xs2 = (ti-3+TX <= TX+3); ys2 = (tj-HY+TY <= TY+HY)
    xu2 = (ti-2+TX <= TX+1); yv2 = (tj-2+TY <= TY+1)
    ga1 = min(i0+ti-3, nxl+ng); ga2 = min(i0+ti-3+TX, nxl+ng)
    gb1 = min(j0+tj-HY, jhi);   gb2 = min(j0+tj-HY+TY, jhi)
    gf1 = min(i0+ti-2, nxl+ng); gf2 = min(i0+ti-2+TX, nxl+ng)
    gi  = min(i0+ti, nxl+ng)
    gd1 = min(j0+tj-2, jhi);    gd2 = min(j0+tj-2+TY, jhi)
    ge  = min(j0+tj, jhi)
    qs2 = 0; qs3 = 0; qs4 = 0; qu2 = 0; qv2 = 0; qo = 0
    ! y-operator of the tile rows (in shared memory), wall term
    if (ti <= 2*nbmax+1) sl(ti-1-nbmax, tj) = tab(ti-1-nbmax, jc)
    hcj = hc(jc)
    vbj = tabbc(1,jc)*vb + tabbc(2,jc)*vt
    ! registers before plane ks: s(ks-3..ks+2), w(ks-2..ks)
    sm3 = 0; wm2 = 0
    sm2 = s(ic,jc,ks-3); sm1 = s(ic,jc,ks-2); s0 = s(ic,jc,ks-1)
    sp1 = s(ic,jc,ks);   sp2 = s(ic,jc,ks+1); sp3 = s(ic,jc,ks+2)
    wm1 = w(ic,jc,ks-2); w0 = w(ic,jc,ks-1); wp1 = w(ic,jc,ks)
    ! loads of plane ks
    qn = s(ic,jc,ks+3)
    qw = w(ic,jc,ks+1)
    qs1 = s(ga1,gb1,ks)
    if (xs2) qs2 = s(ga2,gb1,ks)
    if (ys2) qs3 = s(ga1,gb2,ks)
    if (xs2 .and. ys2) qs4 = s(ga2,gb2,ks)
    qu1 = u(gf1,ge,ks)
    if (xu2) qu2 = u(gf2,ge,ks)
    qv1 = v(gi,gd1,ks)
    if (yv2) qv2 = v(gi,gd2,ks)
    if (fused) qo = rso(ic,jc,ks)
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      ss(ti-3,tj-HY) = qs1
      if (xs2) ss(ti-3+TX,tj-HY) = qs2
      if (ys2) ss(ti-3,tj-HY+TY) = qs3
      if (xs2 .and. ys2) ss(ti-3+TX,tj-HY+TY) = qs4
      su(ti-2,tj) = qu1
      if (xu2) su(ti-2+TX,tj) = qu2
      sv(ti,tj-2) = qv1
      if (yv2) sv(ti,tj-2+TY) = qv2
      sm3 = sm2; sm2 = sm1; sm1 = s0; s0 = sp1; sp1 = sp2; sp2 = sp3; sp3 = qn
      wm2 = wm1; wm1 = w0; w0 = wp1; wp1 = qw
      ro = qo
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qn = s(ic,jc,k+4)
        qw = w(ic,jc,k+2)
        qs1 = s(ga1,gb1,k+1)
        if (xs2) qs2 = s(ga2,gb1,k+1)
        if (ys2) qs3 = s(ga1,gb2,k+1)
        if (xs2 .and. ys2) qs4 = s(ga2,gb2,k+1)
        qu1 = u(gf1,ge,k+1)
        if (xu2) qu2 = u(gf2,ge,k+1)
        qv1 = v(gi,gd1,k+1)
        if (yv2) qv2 = v(gi,gd2,k+1)
        if (fused) qo = rso(ic,jc,k+1)
      end if
      ! ---------------- plane k (as scal_rhs.inc)
      cx = a1*(su(ti,tj)*(s0+ss(ti+1,tj)) - su(ti-1,tj)*(ss(ti-1,tj)+s0)) &
         - a3*(su(ti+1,tj)*(s0+ss(ti+3,tj)) - su(ti-2,tj)*(ss(ti-3,tj)+s0))
      cy = a1*(sv(ti,tj)*(s0+ss(ti,tj+1)) - sv(ti,tj-1)*(ss(ti,tj-1)+s0)) &
         - a3*(sv(ti,tj+1)*(s0+ss(ti,tj+3)) - sv(ti,tj-2)*(ss(ti,tj-3)+s0))
      cz = a1*(w0*(s0+sp1) - wm1*(sm1+s0)) - a3*(wp1*(s0+sp3) - wm2*(sm3+s0))
      vl = vbj; a = 0._rp
      do m = -nbmax, nbmax
        t = sl(m,tj); q = ss(ti,tj+m)
        vl = vl + t*q
        a = a + t*q
      end do
      lap = (l0*s0 + l1*(ss(ti+1,tj)+ss(ti-1,tj)) + l2*(ss(ti+2,tj)+ss(ti-2,tj)) &
             + l3*(ss(ti+3,tj)+ss(ti-3,tj)))*idx2 &
          + (l0*s0 + l1*(sp1+sm1) + l2*(sp2+sm2) + l3*(sp3+sm3))*idz2 + yvis*vl
      uc = b1*(su(ti-1,tj)+su(ti,tj)) - b3*(su(ti-2,tj)+su(ti+1,tj))
      rn = -0.5_rp*(cx*idx + cy/hcj + cz*idz) + kappa*lap + qc + qu*uc
      if (act) then
        if (fused) then
          rs(i,j,k) = s0 + (gdt*rn + zdt*ro + cexp*a + ctot*vbj)
          rso(i,j,k) = rn
        else
          rs(i,j,k) = rn
        end if
      end if
    end do
  end subroutine scal_kernel
  !
  ! launch on the stream of the synchronous OpenACC constructs;
  ! called inside !$acc host_data use_device(u, v, w, s, rs, rso, hc, tab, tabbc)
  subroutine scal_cuf_run(u, v, w, s, rs, rso, hc, tab, tabbc, nxl, ny, nzl, jlo, jhi, kchunk, mode, &
                          idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, mode
    real(rp), intent(in) :: idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: hc(jlo:jhi), tab(-nbmax:nbmax, 1:ny), tabbc(2, 1:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call scal_kernel<<<grid, tblock, 0, st>>>(u, v, w, s, rs, rso, hc, tab, tabbc, nxl, ny, nzl, jlo, jhi, &
      kc, mode, idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot)
    if (.not. slaunched) then
      slaunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'scal_cuf_run: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine scal_cuf_run
  !
  attributes(global) launch_bounds(512, 1) subroutine div_kernel(u, v, w, d, dvt, nxl, ny, nzl, jlo, jhi, kc, &
      idx, idz, fac)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc
    real(rp), value :: idx, idz, fac
    real(rp), device, intent(in)  :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)  :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)  :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(out) :: d(nxl, ny, nzl)
    real(rp), device, intent(in)  :: dvt(-nbmax:nbmax, 1:ny)
    real(rp), shared :: su(-1:TX+1, 1:TY), sv(1:TX, 1-HY:TY+HY), sl(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m, gf1, gf2, ge, gi, gd1, gd2
    logical  :: act, xu2, yv2
    real(rp) :: qu1, qu2, qv1, qv2, qw, wm2, wm1, w0, wp1, s
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries of this thread: su (ti-2, tj) [+TX if xu2], sv (ti, tj-HY) [+TY if yv2]
    xu2 = (ti-2+TX <= TX+1); yv2 = (tj-HY+TY <= TY+HY)
    gf1 = min(i0+ti-2, nxl+ng); gf2 = min(i0+ti-2+TX, nxl+ng); ge = min(j0+tj, jhi)
    gi  = min(i0+ti, nxl+ng);   gd1 = min(j0+tj-HY, jhi);      gd2 = min(j0+tj-HY+TY, jhi)
    qu2 = 0; qv2 = 0
    if (ti <= 2*nbmax+1) sl(ti-1-nbmax, tj) = dvt(ti-1-nbmax, jc)
    wm2 = 0
    wm1 = w(ic,jc,ks-2); w0 = w(ic,jc,ks-1); wp1 = w(ic,jc,ks)
    qw = w(ic,jc,ks+1)
    qu1 = u(gf1,ge,ks)
    if (xu2) qu2 = u(gf2,ge,ks)
    qv1 = v(gi,gd1,ks)
    if (yv2) qv2 = v(gi,gd2,ks)
    do k = ks, ke
      call syncthreads()
      su(ti-2,tj) = qu1
      if (xu2) su(ti-2+TX,tj) = qu2
      sv(ti,tj-HY) = qv1
      if (yv2) sv(ti,tj-HY+TY) = qv2
      wm2 = wm1; wm1 = w0; w0 = wp1; wp1 = qw
      call syncthreads()
      if (k < ke) then
        qw = w(ic,jc,k+2)
        qu1 = u(gf1,ge,k+1)
        if (xu2) qu2 = u(gf2,ge,k+1)
        qv1 = v(gi,gd1,k+1)
        if (yv2) qv2 = v(gi,gd2,k+1)
      end if
      ! as divergence (mod_rhs)
      s = (a1*(su(ti,tj)-su(ti-1,tj)) - a3*(su(ti+1,tj)-su(ti-2,tj)))*idx &
        + (a1*(w0-wm1) - a3*(wp1-wm2))*idz
      do m = -nbmax, nbmax
        s = s + sl(m,tj)*sv(ti,tj+m)
      end do
      if (act) d(i,j,k) = s*fac
    end do
  end subroutine div_kernel
  !
  ! called inside !$acc host_data use_device(u, v, w, d, dvt)
  subroutine div_cuf(u, v, w, d, dvt, nxl, ny, nzl, jlo, jhi, kchunk, idx, idz, fac)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk
    real(rp), intent(in) :: idx, idz, fac
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), d(nxl, ny, nzl), dvt(-nbmax:nbmax, 1:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call div_kernel<<<grid, tblock, 0, st>>>(u, v, w, d, dvt, nxl, ny, nzl, jlo, jhi, kc, idx, idz, fac)
    if (.not. dlaunched) then
      dlaunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'div_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine div_cuf
  !
  ! phi(ii,jj,kk): py in the interior of the rank, ru (halos, y ghost rows) outside
  attributes(device) real(rp) function phiv(py, ph, ii, jj, kk, nxl, ny, nzl, jlo, jhi)
    integer,  value :: ii, jj, kk, nxl, ny, nzl, jlo, jhi
    real(rp), device, intent(in) :: py(nxl, ny, nzl), ph(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    if (ii >= 1 .and. ii <= nxl .and. jj >= 1 .and. jj <= ny .and. kk >= 1 .and. kk <= nzl) then
      phiv = py(ii,jj,kk)
    else
      phiv = ph(ii,jj,kk)
    end if
  end function phiv
  !
  attributes(global) launch_bounds(512, 1) subroutine corr_kernel(u, v, w, p, ph, py, gpt, nxl, ny, nzl, &
      jlo, jhi, kc, fx, fz, fac, sh)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc
    real(rp), value :: fx, fz, fac, sh
    real(rp), device, intent(inout) :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: ph(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: py(nxl, ny, nzl), gpt(-nbmax:nbmax, 0:ny)
    real(rp), shared :: sf(0:TX+2, 1-HY:TY+HY), sg(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m, gx1, gx2, gy1, gy2
    logical  :: act, x2, y2
    real(rp) :: q1, q2, q3, q4, qf, qu, qv, qw, qp, qy, fm1, f0, fp1, fp2, s, uu, vv, ww, pp, yy
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries of this thread: sf (ti-1, tj-HY) [+TX if x2] x [+TY if y2]
    x2 = (ti-1+TX <= TX+2); y2 = (tj-HY+TY <= TY+HY)
    gx1 = min(i0+ti-1, nxl+ng); gx2 = min(i0+ti-1+TX, nxl+ng)
    gy1 = min(j0+tj-HY, jhi);   gy2 = min(j0+tj-HY+TY, jhi)
    q2 = 0; q3 = 0; q4 = 0
    if (ti <= 2*nbmax+1) sg(ti-1-nbmax, tj) = gpt(ti-1-nbmax, jc)
    ! phi(k-1..k+2) of the column: before plane ks phi(ks-1..ks+1), load of phi(ks+2)
    fm1 = 0
    f0  = phiv(py, ph, ic, jc, ks-1, nxl, ny, nzl, jlo, jhi)
    fp1 = phiv(py, ph, ic, jc, ks,   nxl, ny, nzl, jlo, jhi)
    fp2 = phiv(py, ph, ic, jc, ks+1, nxl, ny, nzl, jlo, jhi)
    qf  = phiv(py, ph, ic, jc, ks+2, nxl, ny, nzl, jlo, jhi)
    q1 = phiv(py, ph, gx1, gy1, ks, nxl, ny, nzl, jlo, jhi)
    if (x2) q2 = phiv(py, ph, gx2, gy1, ks, nxl, ny, nzl, jlo, jhi)
    if (y2) q3 = phiv(py, ph, gx1, gy2, ks, nxl, ny, nzl, jlo, jhi)
    if (x2 .and. y2) q4 = phiv(py, ph, gx2, gy2, ks, nxl, ny, nzl, jlo, jhi)
    qu = u(ic,jc,ks); qv = v(ic,jc,ks); qw = w(ic,jc,ks); qp = p(ic,jc,ks); qy = py(ic,jc,ks)
    do k = ks, ke
      call syncthreads()
      sf(ti-1,tj-HY) = q1
      if (x2) sf(ti-1+TX,tj-HY) = q2
      if (y2) sf(ti-1,tj-HY+TY) = q3
      if (x2 .and. y2) sf(ti-1+TX,tj-HY+TY) = q4
      fm1 = f0; f0 = fp1; fp1 = fp2; fp2 = qf
      uu = qu; vv = qv; ww = qw; pp = qp; yy = qy
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qf = phiv(py, ph, ic, jc, k+3, nxl, ny, nzl, jlo, jhi)
        q1 = phiv(py, ph, gx1, gy1, k+1, nxl, ny, nzl, jlo, jhi)
        if (x2) q2 = phiv(py, ph, gx2, gy1, k+1, nxl, ny, nzl, jlo, jhi)
        if (y2) q3 = phiv(py, ph, gx1, gy2, k+1, nxl, ny, nzl, jlo, jhi)
        if (x2 .and. y2) q4 = phiv(py, ph, gx2, gy2, k+1, nxl, ny, nzl, jlo, jhi)
        qu = u(ic,jc,k+1); qv = v(ic,jc,k+1); qw = w(ic,jc,k+1); qp = p(ic,jc,k+1); qy = py(ic,jc,k+1)
      end if
      ! as correct_vel (mod_rhs) and the update of p in project_incremental
      if (act) then
        u(i,j,k) = (uu - fx*(a1*(sf(ti+1,tj)-sf(ti,tj)) - a3*(sf(ti+2,tj)-sf(ti-1,tj)))) + sh
        w(i,j,k) = ww - fz*(a1*(fp1-f0) - a3*(fp2-fm1))
        if (j < ny) then
          s = 0._rp
          do m = -nbmax, nbmax
            s = s + sg(m,tj)*sf(ti,tj+m)
          end do
          v(i,j,k) = vv - fac*s
        end if
        p(i,j,k) = pp + yy
      end if
    end do
  end subroutine corr_kernel
  !
  ! called inside !$acc host_data use_device(u, v, w, p, ph, py, gpt)
  subroutine corr_cuf(u, v, w, p, ph, py, gpt, nxl, ny, nzl, jlo, jhi, kchunk, fx, fz, fac, sh)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk
    real(rp), intent(in) :: fx, fz, fac, sh
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: ph(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), py(nxl, ny, nzl), gpt(-nbmax:nbmax, 0:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call corr_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, ph, py, gpt, nxl, ny, nzl, jlo, jhi, kc, fx, fz, fac, sh)
    if (.not. claunched) then
      claunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'corr_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine corr_cuf
#endif
end module mod_cuf
