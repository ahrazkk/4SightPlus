#ifndef FOURSIGHT_LINK_H
#define FOURSIGHT_LINK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

void link_init(void);
void link_task(void);
bool link_send(const uint8_t *buf, size_t n);  // false = dropped, never blocks
size_t link_read(uint8_t *buf, size_t max);
uint32_t link_tx_dropped(void);

#endif
