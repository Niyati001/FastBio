function rnd(s){return()=>(s=(s*16807)%2147483647)/2147483647}
function tape(c,kind,prog,col,bg){const d=2,w=c.clientWidth,h=c.clientHeight;c.width=w*d;c.height=h*d;const g=c.getContext('2d');g.scale(d,d);
 if(bg){g.fillStyle=bg;g.fillRect(0,0,w,h)}const r=rnd(7);g.fillStyle=col;
 if(kind=='py'){const rows=Math.floor(h/4);for(let i=0;i<9000;i++){const x=r()*w*prog,y=Math.floor(r()*rows)*4+1,l=1+r()*r()*7;g.globalAlpha=.35+r()*.65;g.fillRect(x,y,l,2)}}
 else{const sw=w*760/4820;for(let s=0;s<6;s++){let x=s*sw+1;const ws=[.1,.24,.2,.22,.14,.1];ws.forEach((f,i)=>{g.globalAlpha=1-i*.07;g.fillRect(x,0,f*(sw-3)-2,h);x+=f*(sw-3)})}g.globalAlpha=.25;g.fillRect(6*sw+1,0,(w-6*sw)*.4,h)}}
function patches(c,flags,col,img){const g=c.getContext('2d'),s=c.width/24;g.drawImage(img,0,0,c.width,c.height);g.fillStyle=col;g.globalAlpha=.55;flags.forEach(i=>g.fillRect((i%24)*s,Math.floor(i/24)*s,s-1,s-1))}
