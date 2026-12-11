#pragma once
#include "odas_win.h"
/* ODAS uses close() here for socket descriptors, not FILE handles. */
#define close closesocket
