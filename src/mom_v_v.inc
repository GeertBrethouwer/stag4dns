! viscous part, pressure gradient and update of the mom_v loop body (cnv = cx+cy+cz)
! --- viscous
vl = 0._rp
!$acc loop seq
do m = -nbmax, nbmax
  vl = vl + lyv(m,j)*v(i,j+m,k)
end do
lap = (l0*v(i,j,k) + l1*(v(i+1,j,k)+v(i-1,j,k)) + l2*(v(i+2,j,k)+v(i-2,j,k)) &
       + l3*(v(i+3,j,k)+v(i-3,j,k)))*idx2 &
    + (l0*v(i,j,k) + l1*(v(i,j,k+1)+v(i,j,k-1)) + l2*(v(i,j,k+2)+v(i,j,k-2)) &
       + l3*(v(i,j,k+3)+v(i,j,k-3)))*idz2 + yvis*vl
rn = -cnv + nu*lap
if (fused) then
  gp = 0._rp
  !$acc loop seq
  do m = -nbmax, nbmax
    gp = gp + gpt(m,j)*p(i,j+m,k)
  end do
  rv(i,j,k) = v(i,j,k) + gdt*rn + zdt*rvo(i,j,k) + cexp*vl - pfac*gp
  rvo(i,j,k) = rn
else
  rv(i,j,k) = rn
end if
