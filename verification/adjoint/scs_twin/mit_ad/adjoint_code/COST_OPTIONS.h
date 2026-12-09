#ifndef COST_OPTIONS_H
#define COST_OPTIONS_H
#include "PACKAGES_CONFIG.h"
#include "CPP_OPTIONS.h"

C     Box cost of the adjoint comparison: objf_test only (COST_TILE in this
C     directory), reduced by COST_FINAL with mult_test.
#define ALLOW_COST_TEST
#undef ALLOW_COST_TSQUARED
#undef ALLOW_COST_STATE_FINAL
#undef ALLOW_COST_VECTOR
#undef ALLOW_COST_ATLANTIC_HEAT
#undef ALLOW_COST_ATLANTIC_HEAT_DOMASS
#undef ALLOW_COST_DEPTH
#undef ALLOW_COST_TRACER
#undef ALLOW_COST_TEMP
#undef ALLOW_COST_HFLUXM
#undef ALLOW_DIC_COST
#undef ALLOW_THSICE_COST_TEST
#undef ALLOW_COST_SHELFICE

#ifndef ALLOW_COST
#error the box cost requires the cost package
#endif
#endif
