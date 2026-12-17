#pragma once
#include <mpi.h>
#include <cstdio>
#include <cstdlib>

namespace ballistic_mpi {
// A transport error cannot be repaired by a rank-local exception followed by
// another collective. This also covers communicators using MPI_ERRORS_RETURN.
inline void check(int status,MPI_Comm comm,const char* operation) noexcept {
    if(status==MPI_SUCCESS) return;
    char message[MPI_MAX_ERROR_STRING]={}; int length=0;
    if(MPI_Error_string(status,message,&length)!=MPI_SUCCESS) length=0;
    std::fprintf(stderr,"IMPPY MPI transport failure: %s returned %d (%.*s)\n",
                 operation,status,length,message);
    std::fflush(stderr);
    MPI_Abort(comm==MPI_COMM_NULL ? MPI_COMM_WORLD : comm,status);
    std::abort(); // MPI_Abort is not required to return; never consume failed receives if it does.
}
}
