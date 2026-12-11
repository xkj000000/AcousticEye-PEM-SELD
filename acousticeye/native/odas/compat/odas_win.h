#ifndef ACOUSTICEYE_ODAS_WIN_H
#define ACOUSTICEYE_ODAS_WIN_H
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#define close closesocket
static inline void odas_windows_init(void) {
    WSADATA data;
    if (WSAStartup(MAKEWORD(2,2), &data) != 0) {
        fprintf(stderr,"Cannot initialize Windows sockets.\n");
        exit(EXIT_FAILURE);
    }
}
#endif
