/* =========================================================
 * 纯 JS 小型 MLP：训练(反向传播+Adam)与服务器推理共用同一实现。
 * sizes 例 [149,192,192,1]；ReLU 隐层 + 线性输出。
 * 序列化格式：[4B headerLen][header JSON][float32 权重]
 * ========================================================= */
'use strict';

function mulberry(seed){
  let s=seed>>>0;
  return function(){
    s|=0; s=s+0x6D2B79F5|0;
    let t=Math.imul(s^s>>>15,1|s);
    t=t+Math.imul(t^t>>>7,61|t)^t;
    return ((t^t>>>14)>>>0)/4294967296;
  };
}

function makeMLP(sizes, seed){
  const rng=mulberry(seed||1);
  const L=sizes.length-1, W=[], B=[];
  for(let l=0;l<L;l++){
    const nIn=sizes[l], nOut=sizes[l+1];
    const w=new Float32Array(nIn*nOut);
    const scale=Math.sqrt(6/(nIn+nOut));
    for(let i=0;i<w.length;i++) w[i]=(rng()*2-1)*scale;
    W.push(w); B.push(new Float32Array(nOut));
  }
  return {sizes,L,W,B};
}

function nParams(m){
  let n=0;
  for(let l=0;l<m.L;l++) n+=m.W[l].length+m.B[l].length;
  return n;
}

/* 前向（单样本）。scratch 可传入预分配的 [Float32Array(sizes[1]),...] 避免反复分配 */
function forward1(m, x, scratch){
  let a=x;
  for(let l=0;l<m.L;l++){
    const nIn=m.sizes[l], nOut=m.sizes[l+1], W=m.W[l], b=m.B[l];
    let z;
    if(scratch){ z=scratch[l]; z.fill(0); }
    else z=new Float32Array(nOut);
    for(let o=0;o<nOut;o++){
      let s=b[o];
      const off=o*nIn;
      for(let i=0;i<nIn;i++) s+=W[off+i]*a[i];
      z[o]=(l<m.L-1&&s<0)?0:s;
    }
    a=z;
  }
  return a[0];
}
function makeScratch(m){
  const s=[];
  for(let l=0;l<m.L;l++) s.push(new Float32Array(m.sizes[l+1]));
  return s;
}

function ensureAdam(m, adam){
  if(adam.m) return;
  adam.m=[]; adam.v=[];
  for(let l=0;l<m.L;l++){
    // 权重 + 偏置同层共用一块（前 nw 为 W，后 nb 为 b）
    const n=m.W[l].length+m.B[l].length;
    adam.m.push(new Float32Array(n));
    adam.v.push(new Float32Array(n));
  }
  adam.t=0;
}

/* 训练一个批次。X: B×IN（行主序 Float32Array），Y: B。
 * 梯度逐元素截断 ±1 防炸。返回 MSE。 */
function trainBatch(m, X, Y, B, adam, lr){
  ensureAdam(m, adam);
  const L=m.L, sizes=m.sizes;
  const gW=[], gB=[];
  for(let l=0;l<L;l++){ gW.push(new Float32Array(m.W[l].length)); gB.push(new Float32Array(m.B[l].length)); }
  const acts=[];
  for(let l=0;l<L;l++) acts.push(new Float32Array(sizes[l+1]));
  const dCur=new Float32Array(sizes[L]); // 输出层 delta（尺寸 1）
  // dOut[l]：权重层 l 反传产出的、供权重层 l-1 使用的 delta（每层独立缓冲，避免混叠）
  const dOut=[];
  for(let l=0;l<L;l++) dOut.push(l>0?new Float32Array(sizes[l]):null);
  let loss=0;
  const IN=sizes[0];
  for(let r=0;r<B;r++){
    const xOff=r*IN;
    // forward
    for(let l=0;l<L;l++){
      const nIn=sizes[l], nOut=sizes[l+1], W=m.W[l], b=m.B[l], z=acts[l];
      // 第一层输入是 X 的行切片；隐层激活直接用 acts[l-1]
      if(l===0){
        for(let o=0;o<nOut;o++){
          let s=b[o];
          const off=o*nIn;
          for(let i=0;i<nIn;i++) s+=W[off+i]*X[xOff+i];
          z[o]=(s<0)?0:s;
        }
      }else{
        const a=acts[l-1];
        for(let o=0;o<nOut;o++){
          let s=b[o];
          const off=o*nIn;
          for(let i=0;i<nIn;i++) s+=W[off+i]*a[i];
          z[o]=(l<L-1&&s<0)?0:s;
        }
      }
    }
    const yhat=acts[L-1][0], y=Y[r], e=yhat-y;
    loss+=e*e;
    dCur[0]=2*e/B;
    // backward：d 为本层输入侧 delta（尺寸 nOut），dNext 传给下一更低层（尺寸 nIn）
    for(let l=L-1;l>=0;l--){
      const nIn=sizes[l], nOut=sizes[l+1], W=m.W[l], gw=gW[l], gb=gB[l];
      const d=(l===L-1)?dCur:dOut[l+1];
      const dNext=l>0?dOut[l]:null;
      if(dNext) dNext.fill(0,0,nIn);
      for(let o=0;o<nOut;o++){
        const dv=d[o];
        if(dv===0) continue;
        const off=o*nIn;
        gb[o]+=dv;
        if(l===0){
          for(let i=0;i<nIn;i++) gw[off+i]+=dv*X[xOff+i];
        }else{
          const aPrev=acts[l-1];
          for(let i=0;i<nIn;i++) gw[off+i]+=dv*aPrev[i];
          for(let i=0;i<nIn;i++) dNext[i]+=W[off+i]*dv;
        }
      }
      if(dNext){
        // ReLU 掩码：acts[l-1] 是 relu 后的值，<=0 处梯度为 0
        const zp=acts[l-1];
        for(let i=0;i<nIn;i++) if(zp[i]<=0) dNext[i]=0;
      }
    }
  }
  // Adam 更新
  adam.t++;
  const b1=0.9, b2=0.999, eps=1e-8;
  const bc1=1-Math.pow(b1,adam.t), bc2=1-Math.pow(b2,adam.t);
  const lrT=lr*Math.sqrt(bc2)/bc1;
  for(let l=0;l<L;l++){
    const W=m.W[l], b=m.B[l], gw=gW[l], gb=gB[l];
    const am=adam.m[l], av=adam.v[l];
    const nw=W.length;
    for(let i=0;i<nw;i++){
      let g=gw[i];
      if(g>1) g=1; else if(g<-1) g=-1;
      am[i]=b1*am[i]+(1-b1)*g;
      av[i]=b2*av[i]+(1-b2)*g*g;
      W[i]-=lrT*am[i]/(Math.sqrt(av[i])+eps);
    }
    const nb=b.length;
    for(let i=0;i<nb;i++){
      let g=gb[i];
      if(g>1) g=1; else if(g<-1) g=-1;
      am[nw+i]=b1*am[nw+i]+(1-b1)*g;
      av[nw+i]=b2*av[nw+i]+(1-b2)*g*g;
      b[i]-=lrT*am[nw+i]/(Math.sqrt(av[nw+i])+eps);
    }
  }
  return loss/B;
}

/* —— 序列化 —— */
function serialize(m){
  const header=Buffer.from(JSON.stringify({sizes:m.sizes}));
  const hlen=Buffer.alloc(4);
  hlen.writeUInt32LE(header.length,0);
  let total=0;
  for(let l=0;l<m.L;l++) total+=m.W[l].length+m.B[l].length;
  const body=Buffer.alloc(total*4);
  let off=0;
  for(let l=0;l<m.L;l++){
    body.set(Buffer.from(m.W[l].buffer,m.W[l].byteOffset,m.W[l].byteLength),off); off+=m.W[l].byteLength;
    body.set(Buffer.from(m.B[l].buffer,m.B[l].byteOffset,m.B[l].byteLength),off); off+=m.B[l].byteLength;
  }
  return Buffer.concat([hlen,header,body]);
}
function deserialize(buf){
  const hlen=buf.readUInt32LE(0);
  const meta=JSON.parse(buf.slice(4,4+hlen).toString());
  const sizes=meta.sizes, L=sizes.length-1;
  const m={sizes,L,W:[],B:[]};
  let off=4+hlen;
  for(let l=0;l<L;l++){
    const nw=sizes[l]*sizes[l+1];
    const W=new Float32Array(nw);
    for(let i=0;i<nw;i++) W[i]=buf.readFloatLE(off+i*4);
    off+=nw*4;
    const nb=sizes[l+1];
    const B=new Float32Array(nb);
    for(let i=0;i<nb;i++) B[i]=buf.readFloatLE(off+i*4);
    off+=nb*4;
    m.W.push(W); m.B.push(B);
  }
  return m;
}

/* Adam 状态序列化（断点续训用） */
function serializeAdam(adam){
  let total=0;
  for(let l=0;l<adam.m.length;l++) total+=adam.m[l].length*2;
  const body=Buffer.alloc(total*4+4);
  body.writeUInt32LE(adam.t||0,0);
  let off=4;
  for(let l=0;l<adam.m.length;l++){
    for(const arr of [adam.m[l],adam.v[l]]){
      for(let i=0;i<arr.length;i++){ body.writeFloatLE(arr[i],off); off+=4; }
    }
  }
  return body;
}
function deserializeAdam(m, buf){
  const adam={};
  ensureAdam(m,adam);
  adam.t=buf.readUInt32LE(0);
  let off=4;
  for(let l=0;l<adam.m.length;l++){
    for(const arr of [adam.m[l],adam.v[l]]){
      for(let i=0;i<arr.length;i++){ arr[i]=buf.readFloatLE(off); off+=4; }
    }
  }
  return adam;
}

module.exports={makeMLP,forward1,makeScratch,trainBatch,serialize,deserialize,serializeAdam,deserializeAdam,nParams,mulberry};
