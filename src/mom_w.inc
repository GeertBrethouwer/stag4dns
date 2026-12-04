! body of the mom_w loop over (i,j,k) of mod_rhs.f90, included twice (see zmarch)
! --- x: u interpolated in z at x-faces i-2, i-1, i, i+1
fm3 = b1*(u(i-2,j,k)+u(i-2,j,k+1)) - b3*(u(i-2,j,k-1)+u(i-2,j,k+2))
fm1 = b1*(u(i-1,j,k)+u(i-1,j,k+1)) - b3*(u(i-1,j,k-1)+u(i-1,j,k+2))
fp1 = b1*(u(i  ,j,k)+u(i  ,j,k+1)) - b3*(u(i  ,j,k-1)+u(i  ,j,k+2))
fp3 = b1*(u(i+1,j,k)+u(i+1,j,k+1)) - b3*(u(i+1,j,k-1)+u(i+1,j,k+2))
cx = a1*(fp1*(w(i,j,k)+w(i+1,j,k)) - fm1*(w(i-1,j,k)+w(i,j,k))) &
   - a3*(fp3*(w(i,j,k)+w(i+3,j,k)) - fm3*(w(i-3,j,k)+w(i,j,k)))
cx = 0.5_rp*cx*idx
! --- y: v interpolated in z at y-faces j-2, j-1, j, j+1
fm3 = b1*(v(i,j-2,k)+v(i,j-2,k+1)) - b3*(v(i,j-2,k-1)+v(i,j-2,k+2))
fm1 = b1*(v(i,j-1,k)+v(i,j-1,k+1)) - b3*(v(i,j-1,k-1)+v(i,j-1,k+2))
fp1 = b1*(v(i,j  ,k)+v(i,j  ,k+1)) - b3*(v(i,j  ,k-1)+v(i,j  ,k+2))
fp3 = b1*(v(i,j+1,k)+v(i,j+1,k+1)) - b3*(v(i,j+1,k-1)+v(i,j+1,k+2))
cy = a1*(fp1*(w(i,j,k)+w(i,j+1,k)) - fm1*(w(i,j-1,k)+w(i,j,k))) &
   - a3*(fp3*(w(i,j,k)+w(i,j+3,k)) - fm3*(w(i,j-3,k)+w(i,j,k)))
cy = 0.5_rp*cy/hc(j)
! --- z: w interpolated in z at z-centres k-1, k, k+1, k+2
fm3 = b1*(w(i,j,k-2)+w(i,j,k-1)) - b3*(w(i,j,k-3)+w(i,j,k  ))
fm1 = b1*(w(i,j,k-1)+w(i,j,k  )) - b3*(w(i,j,k-2)+w(i,j,k+1))
fp1 = b1*(w(i,j,k  )+w(i,j,k+1)) - b3*(w(i,j,k-1)+w(i,j,k+2))
fp3 = b1*(w(i,j,k+1)+w(i,j,k+2)) - b3*(w(i,j,k  )+w(i,j,k+3))
cz = a1*(fp1*(w(i,j,k)+w(i,j,k+1)) - fm1*(w(i,j,k-1)+w(i,j,k))) &
   - a3*(fp3*(w(i,j,k)+w(i,j,k+3)) - fm3*(w(i,j,k-3)+w(i,j,k)))
cz = 0.5_rp*cz*idz
! --- viscous (spanwise wall velocity = 0)
vl = 0._rp
!$acc loop seq
do m = -nbmax, nbmax
  vl = vl + lyu(m,j)*w(i,j+m,k)
end do
lap = (l0*w(i,j,k) + l1*(w(i+1,j,k)+w(i-1,j,k)) + l2*(w(i+2,j,k)+w(i-2,j,k)) &
       + l3*(w(i+3,j,k)+w(i-3,j,k)))*idx2 &
    + (l0*w(i,j,k) + l1*(w(i,j,k+1)+w(i,j,k-1)) + l2*(w(i,j,k+2)+w(i,j,k-2)) &
       + l3*(w(i,j,k+3)+w(i,j,k-3)))*idz2 + yvis*vl
rn = -(cx+cy+cz) + nu*lap
if (fused) then
  rw(i,j,k) = w(i,j,k) + gdt*rn + zdt*rwo(i,j,k) + cexp*vl &
            - pgz*(a1*(p(i,j,k+1)-p(i,j,k)) - a3*(p(i,j,k+2)-p(i,j,k-1)))
  rwo(i,j,k) = rn
else
  rw(i,j,k) = rn
end if
