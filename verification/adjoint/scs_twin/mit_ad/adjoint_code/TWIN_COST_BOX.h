#ifndef TWIN_COST_BOX_H
#define TWIN_COST_BOX_H

C     Box of the cost function J of the adjoint comparison (Table 1):
C     box i 64..101, j 56..93, k 0..9 in 0-based LOCOMgcm indices, i.e.
C     MITgcm global i 65..102, j 57..94, k 1..10 (upper 100 m),
C     111.1-118.0 E, 12.1-19.0 N.  V0 is the box volume
C     sum hFacC*rA*drF (60008237261657.96 m^3).
#define TWIN_COST_I0 65
#define TWIN_COST_I1 102
#define TWIN_COST_J0 57
#define TWIN_COST_J1 94
#define TWIN_COST_K1 10
#define TWIN_COST_V0 6.000823726165796D+13

#endif /* TWIN_COST_BOX_H */
