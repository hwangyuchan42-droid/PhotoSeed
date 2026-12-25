#include <immintrin.h>
#include <cstdint>
// Accumulate a contiguous block of 16 output rows in the same order as einsum.
// Aligned by column across each row. No write to the model file.
extern "C" __declspec(dllexport) void dot16(const uint16_t* w,const float* v,double* sum,int cols) {
 for(int i=0;i<cols;i+=16){
   __m256d a=_mm256_setzero_pd(),b=a,c=a,d=a;
   for(int j=0;j<16;j++){
     const auto* p=w+i+j*cols;
     __m256d r=_mm256_set1_pd(v[j]);
     __m256 lo=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
     __m256 hi=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p+8)));
     a=_mm256_add_pd(a,_mm256_mul_pd(r,_mm256_cvtps_pd(_mm256_castps256_ps128(lo))));
     b=_mm256_add_pd(b,_mm256_mul_pd(r,_mm256_cvtps_pd(_mm256_extractf128_ps(lo,1))));
     c=_mm256_add_pd(c,_mm256_mul_pd(r,_mm256_cvtps_pd(_mm256_castps256_ps128(hi))));
     d=_mm256_add_pd(d,_mm256_mul_pd(r,_mm256_cvtps_pd(_mm256_extractf128_ps(hi,1))));
   }
   _mm256_storeu_pd(sum+i,_mm256_add_pd(a,_mm256_loadu_pd(sum+i)));
   _mm256_storeu_pd(sum+i+4,_mm256_add_pd(b,_mm256_loadu_pd(sum+i+4)));
   _mm256_storeu_pd(sum+i+8,_mm256_add_pd(c,_mm256_loadu_pd(sum+i+8)));
   _mm256_storeu_pd(sum+i+12,_mm256_add_pd(d,_mm256_loadu_pd(sum+i+12)));
 }
}
