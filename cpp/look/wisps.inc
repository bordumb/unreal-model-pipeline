// OpenCV 5.1's continuous float remap. The vendor's 4.5.5 remap quantizes the fractional
// coordinates to 1/32 and can move a single wisp from protected to exposed skin.
struct Cubic {
    float a,b,c,d;
};
inline Cubic cubic(float x) {
    float y=1.f-x;
    float a=-.75f*(x*(y*y));
    float b=fma(x*x,fma(1.25f,x,-2.25f),1.f);
    float d=-.75f*(y*(x*x));
    return {a,b,1.f-a-b-d,d};
}
inline float tap(Cubic q, float a,float b,float c,float d) {
    return fma(d,q.d,fma(c,q.c,fma(b,q.b,a*q.a)));
}
inline float wisp_read(WISP_DATA const float *im,int w,int h,int stride,int x,int y) {
    return x>=0 && y>=0 && x<w && y<h ? im[(w*y+x)*stride] : 0.f;
}
inline float wisp_cubic(WISP_DATA const float *p, int w,int h,int x,int y,float dx,float dy) {
    Cubic a=cubic(dx);
    float v[4];
    for(int j=0;j<4;j++)
        v[j]=tap(a,wisp_read(p,w,h,1,x-1,y+j-1),wisp_read(p,w,h,1,x,y+j-1),
                 wisp_read(p,w,h,1,x+1,y+j-1),wisp_read(p,w,h,1,x+2,y+j-1));
    return tap(cubic(dy),v[0],v[1],v[2],v[3]);
}
inline float wisp_linear(WISP_DATA const float *p,int w,int h,int stride,int x,int y,float dx,float dy) {
    float a=wisp_read(p,w,h,stride,x,y),b=wisp_read(p,w,h,stride,x+1,y);
    float c=wisp_read(p,w,h,stride,x,y+1),d=wisp_read(p,w,h,stride,x+1,y+1);
    float top=fma(dx,b-a,a);
    return fma(dy,fma(dx,d-c,c)-top,top);
}
