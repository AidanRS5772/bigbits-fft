// Characterise the Rosetta 2 miscompile. Each case: x5=a, x9=b loaded with vmovq from
// memory, then BODY, then xmm6 low lane stored. Build:
// clang -arch x86_64 -masm=intel -O1 scripts/rosetta-avx-repro.c -o /tmp/rr && arch -x86_64 /tmp/rr
// Every WRONG line is a Rosetta 2 bug: real x86 CPUs print ok everywhere (exit 1 = some case wrong).
#include <stdio.h>
#include <string.h>
#include <stdint.h>
typedef unsigned long long u64;
__attribute__((aligned(32))) static u64 ia[4], ib[4], m[2], out[4], m2[2];
#define CASE(fn, body) static void fn(void){ __asm__ volatile( \
  "vmovq xmm5, qword ptr [%[a]]\n vmovq xmm9, qword ptr [%[b]]\n vmovq xmm7, qword ptr [%[m2]]\n" body \
  "vmovq qword ptr [%[o]], xmm6\n" :: [a]"r"(ia), [b]"r"(ib), [m]"r"(m), [m2]"r"(m2), [o]"r"(out) \
  : "xmm5","xmm6","xmm7","xmm8","xmm9","rax","memory"); }
CASE(c00, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c01, "vcmpunordsd xmm8, xmm9, xmm9\n vmovupd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c02, "vcmpunordsd xmm8, xmm9, xmm9\n vmovsd xmm8, qword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c03, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmm7\n vminsd xmm6, xmm5, xmm8\n")
CASE(c04, "vcmpunordsd xmm8, xmm9, xmm9\n vmovq xmm8, qword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c05, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vmaxsd xmm6, xmm5, xmm8\n")
CASE(c06, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vaddsd xmm6, xmm5, xmm8\n")
CASE(c07, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminpd xmm6, xmm5, xmm8\n")
CASE(c08, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm8, xmm5\n")
CASE(c09, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vmovq rax, xmm8\n vminsd xmm6, xmm5, xmm8\n")
CASE(c10, "vcmpltsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c11, "vcmpeqsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c12, "vcmpunordsd xmm8, xmm5, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c13, "vcmpunordpd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c14, "vxorpd xmm8, xmm8, xmm8\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c15, "vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c16, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vaddsd xmm6, xmm8, xmm5\n")
CASE(c17, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vmulsd xmm6, xmm5, xmm8\n")
CASE(c18, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vmovapd xmm6, xmm8\n")
CASE(c19, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n vcmpunordsd xmm7, xmm8, xmm8\n vblendvpd xmm6, xmm6, xmm5, xmm7\n")
CASE(c20, "vcmpunordsd xmm8, xmm9, xmm9\n movapd xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c21, "vcmpunordsd xmm8, xmm9, xmm9\n vmovaps xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c22, "vcmpunordsd xmm8, xmm9, xmm9\n vmovdqa xmm8, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c23, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd ymm8, ymmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm8\n")
CASE(c24, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vsubsd xmm6, xmm5, xmm8\n")
CASE(c25, "vcmpunordsd xmm1, xmm2, xmm2\n vmovapd xmm1, xmmword ptr [%[m]]\n vminsd xmm6, xmm5, xmm1\n")
CASE(c26, "vcmpunordsd xmm8, xmm9, xmm9\n vmovapd xmm8, xmmword ptr [%[m]]\n vpaddq xmm6, xmm8, xmm9\n")

typedef enum { MIN, MAX, ADD, MUL, SUB, MOV, PADDQ } K;
int main(void){
  struct { const char *n; void (*f)(void); K k; int swap; } t[] = {
    {"c00 cmpunordsd x8; vmovapd x8,[m];  vminsd x6,x5,x8", c00, MIN},
    {"c01 ...; vmovupd xmm load; vminsd", c01, MIN},
    {"c02 ...; vmovsd  m64 load; vminsd", c02, MIN},
    {"c03 ...; vmovapd x8,x7 (reg); vminsd", c03, MIN},
    {"c04 ...; vmovq   m64 load; vminsd", c04, MIN},
    {"c05 ...; vmovapd load; vmaxsd", c05, MAX},
    {"c06 ...; vmovapd load; vaddsd x6,x5,x8", c06, ADD},
    {"c07 ...; vmovapd load; vminpd", c07, MIN},
    {"c08 ...; vmovapd load; vminsd x6,x8,x5", c08, MIN, 1},
    {"c09 ...; load; vmovq rax,x8; vminsd", c09, MIN},
    {"c10 vcmpltsd x8,x9,x9 instead", c10, MIN},
    {"c11 vcmpeqsd x8,x9,x9 instead", c11, MIN},
    {"c12 vcmpunordsd x8,x5,x9 (not self)", c12, MIN},
    {"c13 vcmpunordpd instead", c13, MIN},
    {"c14 vxorpd x8 instead of cmp", c14, MIN},
    {"c15 no prior write of x8", c15, MIN},
    {"c16 ...; vaddsd x6,x8,x5", c16, ADD},
    {"c17 ...; vmulsd", c17, MUL},
    {"c18 ...; vmovapd x6,x8", c18, MOV},
    {"c19 full minNum idiom", c19, MIN},
    {"c20 ...; legacy movapd load", c20, MIN},
    {"c21 ...; vmovaps load", c21, MIN},
    {"c22 ...; vmovdqa load", c22, MIN},
    {"c23 ...; vmovapd ymm load", c23, MIN},
    {"c24 ...; vsubsd", c24, SUB},
    {"c25 same with xmm1/xmm2 (low regs)", c25, MIN},
    {"c26 ...; vpaddq x6,x8,x9", c26, PADDQ},
  };
  #ifndef AV
#define AV 3.0
#endif
  double av = AV, mv = 2.0, bv = 1.0;
  int bad = 0;
  for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
    memset(ia,0,32); memset(ib,0,32); memset(out,0xEE,32);
    memcpy(ia,&av,8); memcpy(ib,&bv,8); memcpy(m,&mv,8); m[1]=0; memcpy(m2,&mv,8); m2[1]=0;
    t[i].f();
    double w; u64 wu;
    switch (t[i].k) { case MIN: w = mv<av?mv:av; break; case MAX: w = av>mv?av:mv; break;
      case ADD: w = av+mv; break; case MUL: w = av*mv; break; case SUB: w = av-mv; break; case MOV: w = mv; break; default: w=0; }
    memcpy(&wu,&w,8);
    if (t[i].k == PADDQ) { u64 x,y; memcpy(&x,&mv,8); memcpy(&y,&bv,8); wu = x+y; }
    int ok = out[0]==wu; bad += !ok;
    printf("%-44s x6.lo=%016llx want=%016llx %s\n", t[i].n, out[0], wu, ok?"ok":"WRONG");
  }
  return bad!=0;
}
