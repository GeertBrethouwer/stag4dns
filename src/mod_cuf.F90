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
! mom_u2_kernel (switch mom_cuf_u2): mom_u_kernel with two adjacent rows of the tile per thread
! (TX x TY/2 threads; same shared memory and arithmetic).
!
! div_kernel, corr_kernel (switch proj_cuf): divergence of u* and the velocity correction of the
! incremental projection (mod_rhs: divergence, correct_vel and the update p = p + phi), same tiling,
! tile height 16 or 8 (proj_cuf_ty; src/proj_kernels.inc is compiled once for each).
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
  ! mom_u2_kernel (switch mom_cuf_u2): the u-equation as mom_u_kernel (same tile of TX x TY points, same
  ! shared memory, same arithmetic), but with TX x TY/2 threads that compute two adjacent rows each
  ! (tile rows ja = 2 tj - 1 and jb = 2 tj): the y-stencils of the two points overlap in shared memory,
  ! and the per-point costs of the barriers, loop and indices are halved. Tile loads: each thread loads
  ! the rows tj + 8 s (s = 0, 1, 2) of the tile arrays (instead of tj, tj + TY of mom_u_kernel).
  ! Launch bound (256, U2MINB): U2MINB = 2 (default) caps the registers at 128 as for mom_u_kernel
  ! (two blocks of 8 warps per SM); build with make ... CUF=1 U2MINB=1 to allow up to 255 (one block per SM).
#ifndef U2MINB
#define U2MINB 2
#endif
  attributes(global) launch_bounds(256, U2MINB) subroutine mom_u2_kernel(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, &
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
    integer,  parameter :: TH = TY/2          ! thread rows; tile rows 1..TY = 2*TH
    real(rp), shared :: su(-2:TX+3, 1-HY:TY+HY), sv(0:TX+2, -1:TY+1), sg(1:TX, -1:TY+1)
    real(rp), shared :: sw(0:TX+2, 1:TY), sp(0:TX+2, 1:TY), sl(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, ic, k, ks, ke, m, ja, jb, jga, jgb, jca, jcb
    integer  :: gx1, gx2, gc1, gc2, gu1, gu2, gu3, gv1, gv2, gv3, ge1, ge2
    logical  :: acta, actb, fused, xu2, xv2, yv3
    real(rp) :: qa1, qa2, qa3, qb1, qb2, qb3, qc1, qc2, qc3, qd1, qd2, qd3
    real(rp) :: qw1, qw2, qw3, qw4, qp1, qp2, qp3, qp4, qna, qnb, qoa, qob, roa, rob
    real(rp) :: am3, am2, am1, a0, ap1, ap2, ap3, awm2, awm1, aw0, awp1, hca, vba
    real(rp) :: bm3, bm2, bm1, b0, bp1, bp2, bp3, bwm2, bwm1, bw0, bwp1, hcb, vbb
    real(rp) :: fm3, fm1, fp1, fp3, cx, cy, cz, cnv, vl, lap, rn
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY
    i = i0+ti; ja = 2*tj-1; jb = 2*tj; jga = j0+ja; jgb = j0+jb
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    acta = (i <= nxl .and. jga <= ny); actb = (i <= nxl .and. jgb <= ny)
    fused = (mode == 1)
    ic = min(i, nxl); jca = min(jga, ny); jcb = min(jgb, ny)
    ! tile entries loaded by this thread: su (ti-3 [+TX if xu2], tj-HY+8s, s = 0..2),
    ! sv (ti-1 [+TX if xv2], tj-2+8s, s = 0, 1 [, 2 if yv3]), sw and sp (ti-1 [+TX if xv2], tj+8s, s = 0, 1)
    xu2 = (ti-3+TX <= TX+3); xv2 = (ti-1+TX <= TX+2); yv3 = (tj-2+2*TH <= TY+1)
    gx1 = min(i0+ti-3, nxl+ng); gx2 = min(i0+ti-3+TX, nxl+ng)
    gc1 = min(i0+ti-1, nxl+ng); gc2 = min(i0+ti-1+TX, nxl+ng)
    gu1 = min(j0+tj-HY, jhi); gu2 = min(j0+tj-HY+TH, jhi); gu3 = min(j0+tj-HY+2*TH, jhi)
    gv1 = min(j0+tj-2, jhi);  gv2 = min(j0+tj-2+TH, jhi);  gv3 = min(j0+tj-2+2*TH, jhi)
    ge1 = min(j0+tj, jhi);    ge2 = min(j0+tj+TH, jhi)
    qb1 = 0; qb2 = 0; qb3 = 0; qc3 = 0; qd1 = 0; qd2 = 0; qd3 = 0
    qw2 = 0; qw4 = 0; qp1 = 0; qp2 = 0; qp3 = 0; qp4 = 0; qoa = 0; qob = 0
    if (ti <= 2*nbmax+1) then
      sl(ti-1-nbmax, tj)    = lyu(ti-1-nbmax, min(j0+tj, ny))
      sl(ti-1-nbmax, tj+TH) = lyu(ti-1-nbmax, min(j0+tj+TH, ny))
    end if
    hca = hc(jca); hcb = hc(jcb)
    vba = lyu_bc(1,jca)*uwb + lyu_bc(2,jca)*uwt
    vbb = lyu_bc(1,jcb)*uwb + lyu_bc(2,jcb)*uwt
    am3 = 0; awm2 = 0; bm3 = 0; bwm2 = 0
    am2 = u(ic,jca,ks-3); am1 = u(ic,jca,ks-2); a0 = u(ic,jca,ks-1)
    ap1 = u(ic,jca,ks);   ap2 = u(ic,jca,ks+1); ap3 = u(ic,jca,ks+2)
    bm2 = u(ic,jcb,ks-3); bm1 = u(ic,jcb,ks-2); b0 = u(ic,jcb,ks-1)
    bp1 = u(ic,jcb,ks);   bp2 = u(ic,jcb,ks+1); bp3 = u(ic,jcb,ks+2)
    awm1 = b1*(w(ic,jca,ks-2)+w(ic+1,jca,ks-2)) - b3*(w(ic-1,jca,ks-2)+w(ic+2,jca,ks-2))
    aw0  = b1*(w(ic,jca,ks-1)+w(ic+1,jca,ks-1)) - b3*(w(ic-1,jca,ks-1)+w(ic+2,jca,ks-1))
    awp1 = b1*(w(ic,jca,ks  )+w(ic+1,jca,ks  )) - b3*(w(ic-1,jca,ks  )+w(ic+2,jca,ks  ))
    bwm1 = b1*(w(ic,jcb,ks-2)+w(ic+1,jcb,ks-2)) - b3*(w(ic-1,jcb,ks-2)+w(ic+2,jcb,ks-2))
    bw0  = b1*(w(ic,jcb,ks-1)+w(ic+1,jcb,ks-1)) - b3*(w(ic-1,jcb,ks-1)+w(ic+2,jcb,ks-1))
    bwp1 = b1*(w(ic,jcb,ks  )+w(ic+1,jcb,ks  )) - b3*(w(ic-1,jcb,ks  )+w(ic+2,jcb,ks  ))
    ! loads of plane ks
    qna = u(ic,jca,ks+3); qnb = u(ic,jcb,ks+3)
    qa1 = u(gx1,gu1,ks); qa2 = u(gx1,gu2,ks); qa3 = u(gx1,gu3,ks)
    if (xu2) then
      qb1 = u(gx2,gu1,ks); qb2 = u(gx2,gu2,ks); qb3 = u(gx2,gu3,ks)
    end if
    qc1 = v(gc1,gv1,ks); qc2 = v(gc1,gv2,ks)
    if (yv3) qc3 = v(gc1,gv3,ks)
    if (xv2) then
      qd1 = v(gc2,gv1,ks); qd2 = v(gc2,gv2,ks)
      if (yv3) qd3 = v(gc2,gv3,ks)
    end if
    qw1 = w(gc1,ge1,ks+1); qw3 = w(gc1,ge2,ks+1)
    if (xv2) then
      qw2 = w(gc2,ge1,ks+1); qw4 = w(gc2,ge2,ks+1)
    end if
    if (fused) then
      qp1 = p(gc1,ge1,ks); qp3 = p(gc1,ge2,ks)
      if (xv2) then
        qp2 = p(gc2,ge1,ks); qp4 = p(gc2,ge2,ks)
      end if
      qoa = ruo(ic,jca,ks); qob = ruo(ic,jcb,ks)
    end if
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      su(ti-3,tj-HY) = qa1; su(ti-3,tj-HY+TH) = qa2; su(ti-3,tj-HY+2*TH) = qa3
      if (xu2) then
        su(ti-3+TX,tj-HY) = qb1; su(ti-3+TX,tj-HY+TH) = qb2; su(ti-3+TX,tj-HY+2*TH) = qb3
      end if
      sv(ti-1,tj-2) = qc1; sv(ti-1,tj-2+TH) = qc2
      if (yv3) sv(ti-1,tj-2+2*TH) = qc3
      if (xv2) then
        sv(ti-1+TX,tj-2) = qd1; sv(ti-1+TX,tj-2+TH) = qd2
        if (yv3) sv(ti-1+TX,tj-2+2*TH) = qd3
      end if
      sw(ti-1,tj) = qw1; sw(ti-1,tj+TH) = qw3
      sp(ti-1,tj) = qp1; sp(ti-1,tj+TH) = qp3
      if (xv2) then
        sw(ti-1+TX,tj) = qw2; sw(ti-1+TX,tj+TH) = qw4
        sp(ti-1+TX,tj) = qp2; sp(ti-1+TX,tj+TH) = qp4
      end if
      am3 = am2; am2 = am1; am1 = a0; a0 = ap1; ap1 = ap2; ap2 = ap3; ap3 = qna
      bm3 = bm2; bm2 = bm1; bm1 = b0; b0 = bp1; bp1 = bp2; bp2 = bp3; bp3 = qnb
      roa = qoa; rob = qob
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qna = u(ic,jca,k+4); qnb = u(ic,jcb,k+4)
        qa1 = u(gx1,gu1,k+1); qa2 = u(gx1,gu2,k+1); qa3 = u(gx1,gu3,k+1)
        if (xu2) then
          qb1 = u(gx2,gu1,k+1); qb2 = u(gx2,gu2,k+1); qb3 = u(gx2,gu3,k+1)
        end if
        qc1 = v(gc1,gv1,k+1); qc2 = v(gc1,gv2,k+1)
        if (yv3) qc3 = v(gc1,gv3,k+1)
        if (xv2) then
          qd1 = v(gc2,gv1,k+1); qd2 = v(gc2,gv2,k+1)
          if (yv3) qd3 = v(gc2,gv3,k+1)
        end if
        qw1 = w(gc1,ge1,k+2); qw3 = w(gc1,ge2,k+2)
        if (xv2) then
          qw2 = w(gc2,ge1,k+2); qw4 = w(gc2,ge2,k+2)
        end if
        if (fused) then
          qp1 = p(gc1,ge1,k+1); qp3 = p(gc1,ge2,k+1)
          if (xv2) then
            qp2 = p(gc2,ge1,k+1); qp4 = p(gc2,ge2,k+1)
          end if
          qoa = ruo(ic,jca,k+1); qob = ruo(ic,jcb,k+1)
        end if
      end if
      ! v interpolated in x at the y-faces of the tile (each face once): the rows of sv loaded by this thread
      sg(ti,tj-2) = b1*(sv(ti,tj-2)+sv(ti+1,tj-2)) - b3*(sv(ti-1,tj-2)+sv(ti+2,tj-2))
      sg(ti,tj-2+TH) = b1*(sv(ti,tj-2+TH)+sv(ti+1,tj-2+TH)) - b3*(sv(ti-1,tj-2+TH)+sv(ti+2,tj-2+TH))
      if (yv3) sg(ti,tj-2+2*TH) = b1*(sv(ti,tj-2+2*TH)+sv(ti+1,tj-2+2*TH)) &
                                - b3*(sv(ti-1,tj-2+2*TH)+sv(ti+2,tj-2+2*TH))
      call syncthreads()
      ! ---------------- plane k, row ja
      awm2 = awm1; awm1 = aw0; aw0 = awp1
      awp1 = b1*(sw(ti,ja)+sw(ti+1,ja)) - b3*(sw(ti-1,ja)+sw(ti+2,ja))
      fm3 = b1*(su(ti-2,ja)+su(ti-1,ja)) - b3*(su(ti-3,ja)+su(ti  ,ja))
      fm1 = b1*(su(ti-1,ja)+su(ti  ,ja)) - b3*(su(ti-2,ja)+su(ti+1,ja))
      fp1 = b1*(su(ti  ,ja)+su(ti+1,ja)) - b3*(su(ti-1,ja)+su(ti+2,ja))
      fp3 = b1*(su(ti+1,ja)+su(ti+2,ja)) - b3*(su(ti  ,ja)+su(ti+3,ja))
      cx = a1*(fp1*(a0+su(ti+1,ja)) - fm1*(su(ti-1,ja)+a0)) &
         - a3*(fp3*(a0+su(ti+3,ja)) - fm3*(su(ti-3,ja)+a0))
      cx = 0.5_rp*cx*idx
      fm3 = sg(ti,ja-2); fm1 = sg(ti,ja-1); fp1 = sg(ti,ja); fp3 = sg(ti,ja+1)
      cy = a1*(fp1*(a0+su(ti,ja+1)) - fm1*(su(ti,ja-1)+a0)) &
         - a3*(fp3*(a0+su(ti,ja+3)) - fm3*(su(ti,ja-3)+a0))
      cy = 0.5_rp*cy/hca
      cz = a1*(aw0*(a0+ap1) - awm1*(am1+a0)) - a3*(awp1*(a0+ap3) - awm2*(am3+a0))
      cz = 0.5_rp*cz*idz
      cnv = cx+cy+cz
      vl = 0._rp
      do m = -nbmax, nbmax
        vl = vl + sl(m,ja)*su(ti,ja+m)
      end do
      lap = (l0*a0 + l1*(su(ti+1,ja)+su(ti-1,ja)) + l2*(su(ti+2,ja)+su(ti-2,ja)) &
             + l3*(su(ti+3,ja)+su(ti-3,ja)))*idx2 &
          + (l0*a0 + l1*(ap1+am1) + l2*(ap2+am2) + l3*(ap3+am3))*idz2 + yvis*(vl + vba)
      rn = -cnv + nu*lap + fx
      if (acta) then
        if (fused) then
          ru(i,jga,k) = a0 + gdt*rn + zdt*roa + cexp*vl + ctot*vba &
                      - pgx*(a1*(sp(ti+1,ja)-sp(ti,ja)) - a3*(sp(ti+2,ja)-sp(ti-1,ja)))
          ruo(i,jga,k) = rn
        else
          ru(i,jga,k) = rn
        end if
      end if
      ! ---------------- plane k, row jb
      bwm2 = bwm1; bwm1 = bw0; bw0 = bwp1
      bwp1 = b1*(sw(ti,jb)+sw(ti+1,jb)) - b3*(sw(ti-1,jb)+sw(ti+2,jb))
      fm3 = b1*(su(ti-2,jb)+su(ti-1,jb)) - b3*(su(ti-3,jb)+su(ti  ,jb))
      fm1 = b1*(su(ti-1,jb)+su(ti  ,jb)) - b3*(su(ti-2,jb)+su(ti+1,jb))
      fp1 = b1*(su(ti  ,jb)+su(ti+1,jb)) - b3*(su(ti-1,jb)+su(ti+2,jb))
      fp3 = b1*(su(ti+1,jb)+su(ti+2,jb)) - b3*(su(ti  ,jb)+su(ti+3,jb))
      cx = a1*(fp1*(b0+su(ti+1,jb)) - fm1*(su(ti-1,jb)+b0)) &
         - a3*(fp3*(b0+su(ti+3,jb)) - fm3*(su(ti-3,jb)+b0))
      cx = 0.5_rp*cx*idx
      fm3 = sg(ti,jb-2); fm1 = sg(ti,jb-1); fp1 = sg(ti,jb); fp3 = sg(ti,jb+1)
      cy = a1*(fp1*(b0+su(ti,jb+1)) - fm1*(su(ti,jb-1)+b0)) &
         - a3*(fp3*(b0+su(ti,jb+3)) - fm3*(su(ti,jb-3)+b0))
      cy = 0.5_rp*cy/hcb
      cz = a1*(bw0*(b0+bp1) - bwm1*(bm1+b0)) - a3*(bwp1*(b0+bp3) - bwm2*(bm3+b0))
      cz = 0.5_rp*cz*idz
      cnv = cx+cy+cz
      vl = 0._rp
      do m = -nbmax, nbmax
        vl = vl + sl(m,jb)*su(ti,jb+m)
      end do
      lap = (l0*b0 + l1*(su(ti+1,jb)+su(ti-1,jb)) + l2*(su(ti+2,jb)+su(ti-2,jb)) &
             + l3*(su(ti+3,jb)+su(ti-3,jb)))*idx2 &
          + (l0*b0 + l1*(bp1+bm1) + l2*(bp2+bm2) + l3*(bp3+bm3))*idz2 + yvis*(vl + vbb)
      rn = -cnv + nu*lap + fx
      if (actb) then
        if (fused) then
          ru(i,jgb,k) = b0 + gdt*rn + zdt*rob + cexp*vl + ctot*vbb &
                      - pgx*(a1*(sp(ti+1,jb)-sp(ti,jb)) - a3*(sp(ti+2,jb)-sp(ti-1,jb)))
          ruo(i,jgb,k) = rn
        else
          ru(i,jgb,k) = rn
        end if
      end if
    end do
  end subroutine mom_u2_kernel
  !
  ! launch on the stream of the synchronous OpenACC constructs (ordered with the OpenACC kernels);
  ! called inside !$acc host_data use_device(u, v, w, p, ru, ruo, hc, lyu, lyu_bc)
  ! upt: points per thread, 1 (mom_u_kernel) or 2 (mom_u2_kernel, two adjacent rows per thread)
  subroutine mom_u_cuf(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl, ny, nzl, jlo, jhi, kchunk, mode, &
                       idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx, upt)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, mode, upt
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
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    if (upt == 2) then
      tblock = dim3(TX, TY/2, 1)
      call mom_u2_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl, ny, nzl, jlo, jhi, &
        kc, mode, idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    else
      tblock = dim3(TX, TY, 1)
      call mom_u_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl, ny, nzl, jlo, jhi, &
        kc, mode, idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    end if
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
  ! tiles 32 x 16 (one block of 512 threads per SM) and 32 x 8 (two blocks of 256 per SM, same register
  ! budget: 128 per thread; the barriers of the two blocks are independent), switch proj_cuf_ty
#define KTY 16
#define KLB 512, 1
#define DIVK div_kernel
#define CORRK corr_kernel
#include "proj_kernels.inc"
#undef KTY
#undef KLB
#undef DIVK
#undef CORRK
#define KTY 8
#define KLB 256, 2
#define DIVK div_kernel8
#define CORRK corr_kernel8
#include "proj_kernels.inc"
#undef KTY
#undef KLB
#undef DIVK
#undef CORRK
  !
  !
  ! called inside !$acc host_data use_device(u, v, w, d, dvt)
  subroutine div_cuf(u, v, w, d, dvt, nxl, ny, nzl, jlo, jhi, kchunk, ty, idx, idz, fac)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, ty   ! ty: tile height, 16 or 8
    real(rp), intent(in) :: idx, idz, fac
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), d(nxl, ny, nzl), dvt(-nbmax:nbmax, 1:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    if (ty == 8) then
      tblock = dim3(TX, 8, 1)
      grid = dim3((nxl+TX-1)/TX, (ny+7)/8, (nzl+kc-1)/kc)
      call div_kernel8<<<grid, tblock, 0, st>>>(u, v, w, d, dvt, nxl, ny, nzl, jlo, jhi, kc, idx, idz, fac)
    else
      tblock = dim3(TX, 16, 1)
      grid = dim3((nxl+TX-1)/TX, (ny+15)/16, (nzl+kc-1)/kc)
      call div_kernel<<<grid, tblock, 0, st>>>(u, v, w, d, dvt, nxl, ny, nzl, jlo, jhi, kc, idx, idz, fac)
    end if
    if (.not. dlaunched) then
      dlaunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'div_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine div_cuf
  !
  !
  ! called inside !$acc host_data use_device(u, v, w, p, ph, py, gpt)
  subroutine corr_cuf(u, v, w, p, ph, py, gpt, nxl, ny, nzl, jlo, jhi, kchunk, ty, fx, fz, fac, sh)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, ty   ! ty: tile height, 16 or 8
    real(rp), intent(in) :: fx, fz, fac, sh
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: ph(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), py(nxl, ny, nzl), gpt(-nbmax:nbmax, 0:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    if (ty == 8) then
      tblock = dim3(TX, 8, 1)
      grid = dim3((nxl+TX-1)/TX, (ny+7)/8, (nzl+kc-1)/kc)
      call corr_kernel8<<<grid, tblock, 0, st>>>(u, v, w, p, ph, py, gpt, nxl, ny, nzl, jlo, jhi, kc, fx, fz, fac, sh)
    else
      tblock = dim3(TX, 16, 1)
      grid = dim3((nxl+TX-1)/TX, (ny+15)/16, (nzl+kc-1)/kc)
      call corr_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, ph, py, gpt, nxl, ny, nzl, jlo, jhi, kc, fx, fz, fac, sh)
    end if
    if (.not. claunched) then
      claunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'corr_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine corr_cuf
#endif
end module mod_cuf
