#include "COST_OPTIONS.h"
#include "TWIN_COST_BOX.h"

      SUBROUTINE COST_TILE( myTime, myIter, myThid )
C     Cost of the adjoint comparison (Table 1):
C       J = (1/V0) SUM_box theta*hFacC*rA*drF
C     after the last step of the run, the box of TWIN_COST_BOX.h.
C     model/src/forward_step.F advances myIter to the completed step
C     before it calls COST_TILE, so myIter .EQ. nEndIter selects the state
C     at the end of the final step.
C     Lat-lon tiles without exch2: a global (i,j) belongs to exactly one
C     tile interior, so no cell is counted twice; COST_FINAL applies
C     mult_test and the global sum over tiles.
      IMPLICIT NONE
#include "SIZE.h"
#include "EEPARAMS.h"
#include "PARAMS.h"
#include "DYNVARS.h"
#include "GRID.h"
#include "cost.h"

      _RL myTime
      INTEGER myIter, myThid
      INTEGER bi, bj, i, j, k, iGlobal, jGlobal
      _RL tileSum

      IF ( myIter.EQ.nEndIter ) THEN
        DO bj=myByLo(myThid),myByHi(myThid)
          DO bi=myBxLo(myThid),myBxHi(myThid)
            tileSum = 0. _d 0
            DO k=1,TWIN_COST_K1
              DO j=1,sNy
                jGlobal = myYGlobalLo-1+(bj-1)*sNy+j
                DO i=1,sNx
                  iGlobal = myXGlobalLo-1+(bi-1)*sNx+i
                  IF ( iGlobal.GE.TWIN_COST_I0 .AND.
     &                 iGlobal.LE.TWIN_COST_I1 .AND.
     &                 jGlobal.GE.TWIN_COST_J0 .AND.
     &                 jGlobal.LE.TWIN_COST_J1 ) THEN
                    tileSum = tileSum + theta(i,j,k,bi,bj)
     &                   * hFacC(i,j,k,bi,bj) * rA(i,j,bi,bj)
     &                   * drF(k)
                  ENDIF
                ENDDO
              ENDDO
            ENDDO
            objf_test(bi,bj) = objf_test(bi,bj)
     &           + tileSum / TWIN_COST_V0
          ENDDO
        ENDDO
      ENDIF
      RETURN
      END
