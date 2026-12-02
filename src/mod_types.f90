!-----------------------------------------------------------------------
! stag4dns -- kinds, constants and 4th-order staggered stencil coefficients
!-----------------------------------------------------------------------
module mod_types
  use, intrinsic :: iso_fortran_env, only: real64, int64
  implicit none
  integer, parameter :: rp = real64
  integer, parameter :: i8 = int64
  real(rp), parameter :: pi = acos(-1._rp)
  !
  integer, parameter :: ng    = 3   ! halo width in the periodic directions x and z
  integer, parameter :: ngy   = 4   ! ghost layers below/above the walls (y)
  integer, parameter :: nbmax = 4   ! max half-bandwidth of the y-operator tables
  !
  ! 4th-order staggered first derivative / Morinishi split weights:
  !   d f/dx ~ [ a1*(f(+1/2)-f(-1/2)) - a3*(f(+3/2)-f(-3/2)) ] / dx
  real(rp), parameter :: a1 = 9._rp/8._rp, a3 = 1._rp/24._rp
  ! 4th-order mid-point interpolation:
  !   f(0) ~ b1*(f(+1/2)+f(-1/2)) - b3*(f(+3/2)+f(-3/2))
  real(rp), parameter :: b1 = 9._rp/16._rp, b3 = 1._rp/16._rp
  ! 7-point Laplacian D4*G4 on a uniform periodic grid (times 1/dx^2)
  real(rp), parameter :: l0 = -365._rp/144._rp, l1 = 87._rp/64._rp, &
                         l2 = -3._rp/32._rp,    l3 = 1._rp/576._rp
end module mod_types
