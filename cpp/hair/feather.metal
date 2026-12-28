// Classify projected strands, reserving any near-threshold comparisons for exact CPU evaluation.
kernel void fb_feather(device const float4 *points [[buffer(0)]],
                       device const float4 *maps [[buffer(1)]],
                       device uchar *keep [[buffer(2)]],
                       constant int *dim [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    int width=dim[0],height=dim[1],k=dim[2];
    bool uncertain=false;
    for(int j=0;j<k;j++){
        float4 q=points[i*k+j];
        if(!all(isfinite(q))) {uncertain=true;continue;}
        if(q.x<0||q.y<0||q.x>width-1||q.y>height-1) continue;
        int x=int(q.x),y=int(q.y);
        float u=q.x-x,v=q.y-y;
        if(!u||!v){uncertain=true; continue;}
        int h=x+width*y;
        float3 a=maps[h].xyz,b=maps[h+1].xyz,c=maps[h+width].xyz,d=maps[h+width+1].xyz;
        float3 sample=mix(mix(a,b,u),mix(c,d,u),v);
        // A rounded coordinate can move by at most one float spacing.
        // Integer cell boundaries were excluded above. Include pixel and
        // interpolation rounding, draw threshold and projected-depth error.
        float3 low=min(min(a,b),min(c,d)),high=max(max(a,b),max(c,d));
        float3 error=(high-low)*(q.x+q.y+1.f)*1.3e-7f + max(high,1.f)*2.e-6f;
        error.x+=abs(q.z)*2.e-7f;
        float3 lo=sample-error,hi=sample+error;
        if(lo.x>=1.e4f||q.z>=hi.x+.1f||hi.y<=.5f||lo.z>q.w*.97f)continue;
        if(hi.x<1.e4f&&q.z<lo.x+.1f&&lo.y>.5f&&hi.z<q.w*.97f){
            keep[i]=0;return;
        }
        uncertain=true;
    }
    keep[i]=uncertain?2:1;
}
