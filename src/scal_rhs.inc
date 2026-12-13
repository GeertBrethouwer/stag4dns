! body of the scal_rhs loop over (i,j,k) of mod_scalar.f90, included in scalar_rhs (OpenACC loop)
! s at the centre i: fluxing u at faces i (+1/2), i-1 (-1/2), i+1 (+3/2), i-2 (-3/2)
cx = a1*(u(i,j,k)*(s(i,j,k)+s(i+1,j,k)) - u(i-1,j,k)*(s(i-1,j,k)+s(i,j,k))) &
   - a3*(u(i+1,j,k)*(s(i,j,k)+s(i+3,j,k)) - u(i-2,j,k)*(s(i-3,j,k)+s(i,j,k)))
cy = a1*(v(i,j,k)*(s(i,j,k)+s(i,j+1,k)) - v(i,j-1,k)*(s(i,j-1,k)+s(i,j,k))) &
   - a3*(v(i,j+1,k)*(s(i,j,k)+s(i,j+3,k)) - v(i,j-2,k)*(s(i,j-3,k)+s(i,j,k)))
cz = a1*(w(i,j,k)*(s(i,j,k)+s(i,j,k+1)) - w(i,j,k-1)*(s(i,j,k-1)+s(i,j,k))) &
   - a3*(w(i,j,k+1)*(s(i,j,k)+s(i,j,k+3)) - w(i,j,k-2)*(s(i,j,k-3)+s(i,j,k)))
vl = tabbc(1,j)*vb + tabbc(2,j)*vt
!$acc loop seq
do m = -nbmax, nbmax
  vl = vl + tab(m,j)*s(i,j+m,k)
end do
lap = (l0*s(i,j,k) + l1*(s(i+1,j,k)+s(i-1,j,k)) + l2*(s(i+2,j,k)+s(i-2,j,k)) &
       + l3*(s(i+3,j,k)+s(i-3,j,k)))*idx2 &
    + (l0*s(i,j,k) + l1*(s(i,j,k+1)+s(i,j,k-1)) + l2*(s(i,j,k+2)+s(i,j,k-2)) &
       + l3*(s(i,j,k+3)+s(i,j,k-3)))*idz2 + yvis*vl
uc = b1*(u(i-1,j,k)+u(i,j,k)) - b3*(u(i-2,j,k)+u(i+1,j,k))     ! u at the cell centre
rn = -0.5_rp*(cx*idx + cy/hc(j) + cz*idz) + kappa*lap + qc + qu*uc
if (fused) then
  ! explicit part of the theta-method substage; the new value (before the implicit y-solve) into rs
  a = 0._rp
  !$acc loop seq
  do m = -nbmax, nbmax
    a = a + tab(m,j)*s(i,j+m,k)
  end do
  rs(i,j,k) = s(i,j,k) + (gdt*rn + zdt*rso(i,j,k) + cexp*a + ctot*(tabbc(1,j)*vb + tabbc(2,j)*vt))
  rso(i,j,k) = rn
else
  rs(i,j,k) = rn
end if
