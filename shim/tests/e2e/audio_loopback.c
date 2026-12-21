// Test-only address mapping for the two URL-specific audio headers. The network
// namespace has only loopback. Both virtual destinations share one ephemeral mock.
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <netdb.h>
#include <stdlib.h>
#include <string.h>

int getaddrinfo(const char *host, const char *service, const struct addrinfo *hints,
                struct addrinfo **result) {
    __typeof__(&getaddrinfo) lookup = dlsym(RTLD_NEXT, "getaddrinfo");
    if (host && strcmp(host, "127.0.0.1") == 0)
        host = "127.0.0.1";
    return lookup(host, service, hints, result);
}

int connect(int fd, const struct sockaddr *address, socklen_t size) {
    __typeof__(&connect) dial = dlsym(RTLD_NEXT, "connect");
    if (address && address->sa_family == AF_INET && size == sizeof(struct sockaddr_in)) {
        struct sockaddr_in local;
        memcpy(&local, address, sizeof(local));
        if (local.sin_addr.s_addr != htonl(INADDR_LOOPBACK)) {
            errno = ENETUNREACH;
            return -1;
        }
        int port = ntohs(local.sin_port);
        if (port == 31411 || port == 31420) {
            local.sin_port = htons(atoi(getenv("TEST_AUDIO_PORT")));
            return dial(fd, (const struct sockaddr *)&local, sizeof(local));
        }
    }
    return dial(fd, address, size);
}
