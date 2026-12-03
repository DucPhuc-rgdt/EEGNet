#ifndef EEGNET_REGS_H
#define EEGNET_REGS_H

#include "xil_io.h"
#include "xparameters.h"

#ifndef EEGNET_BASEADDR
  #ifdef XPAR_EEGNET_IP_0_S00_AXI_BASEADDR
    #define EEGNET_BASEADDR  XPAR_EEGNET_IP_0_S00_AXI_BASEADDR
  #else
    #error "Chua xac dinh EEGNET_BASEADDR: xem xparameters.h roi sua eegnet_regs.h"
  #endif
#endif

#define EEGNET_REG_CTRL        0x00u   // [1:0] = {soft_reset, start}
#define EEGNET_REG_STATUS      0x04u   // [7:0] = {cur_state(4bit), 0, W_ERR, full_write_pixel, done}
#define EEGNET_REG_W_ADDR      0x08u   
#define EEGNET_REG_W_LO        0x0Cu   // wdata[31:0]  = lane1:lane0 
#define EEGNET_REG_W_HI        0x10u   // wdata[63:32] = lane3:lane2
#define EEGNET_REG_RESULT_SF0  0x14u
#define EEGNET_REG_RESULT_SF1  0x18u
#define EEGNET_REG_LABEL       0x1Cu

/* CTRL */
#define EEGNET_CTRL_START      (1u << 0)
#define EEGNET_CTRL_SOFT_RESET (1u << 1)

/* STATUS */
#define EEGNET_ST_DONE         (1u << 0)
#define EEGNET_ST_FULL_PIXEL   (1u << 1)
#define EEGNET_ST_W_ERR        (1u << 2)
#define EEGNET_ST_STATE_SHIFT  4
#define EEGNET_ST_STATE_MASK   (0xFu << EEGNET_ST_STATE_SHIFT)

#define EEGNET_STATE_IDLE        0u
#define EEGNET_STATE_LOAD_INPUT  1u

#define EEGNET_NUM_WEIGHT_WORDS  280u
#define EEGNET_IMG_PIXELS        15360u              
#define EEGNET_IMG_BYTES         (EEGNET_IMG_PIXELS * 2u)   // 30720

#define EEGNET_RD(off)        Xil_In32(EEGNET_BASEADDR + (off))                 // lệnh đọc word 32 bit từ địa chỉ
#define EEGNET_WR(off, val)   Xil_Out32(EEGNET_BASEADDR + (off), (u32)(val))    // lệnh ghi giá trị val (32-bit) vào địa chỉ

#define EEGNET_STATE()        ((EEGNET_RD(EEGNET_REG_STATUS) & EEGNET_ST_STATE_MASK) >> EEGNET_ST_STATE_SHIFT)  // lệnh đọc cur_state

#endif 
