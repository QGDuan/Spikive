'use strict';
// One family of physical rows. All four releases execute in a browser worker.
const Plans30=(()=>{
 const modes=Object.freeze({
  'v0.0':{id:'V0.0',name:'V0.0',supervised:true},
  'v0.1':{id:'V0.1',name:'V0.1',joint:true,supervised:false},
  'v0.0-wb':{id:'V0.0-WB',name:'V0.0-WB',joint:true,supervised:true,archived:true},
  'v0.1-m':{id:'V0.1M',name:'V0.1M',joint:true,supervised:true,direct:true}
 });
 const key=()=>document.getElementById('teacher').value==='sam2'&&document.getElementById('scene').value!=='local'
   ?document.getElementById('decoder28').value:'v0.0';
 const now=()=>modes[key()];
 const surface=sc=>GSN29.surfaces[sc];
 // Never identify the previous Mask graph by its reused label alone.
 const pinned=Object.freeze({"v0.1":{"bonsai":"8bf5912ae8b1b2a853bb91e59d433ff7ae376ccc01c9ad1c6d7df03c670d4427","d_Barn":"5c47d7fa7e5bfeb4a5f665e420ab88c8ebba62a82c1a3e725df28306539cef0d","d_Catepillar":"05c77185df3978519144e3e17ccccb0347113eaecfc307f804f073ada137d2e8","d_Horse":"3a9d340c8b64fc260fd185901265714f085ad71f08c030ce5357a05201559e5f","d_Playground":"4eab5c5571331ee0878a3b1d81474980839727c8c7cfd8879174ca830f322661","d_Train":"fe59dc93b14add9a85b1c75ea3ab603ac6b4991cfdbf591ea4ed03f87bf91c9d","d_Truck":"9960109cd2eed89443c26f705cc9cbed3e694a3fd185ab0c68c8e0550e2ae5dc","d_bicycle":"07f3acd6807609a53529f1f307203db8f7b8afc3ab9fb26a3b7e8b607b389f23","d_bonsai":"063bed35743571552bb9c2f1788f7e49797e74c813c0cea30430e3298bbdb30b","d_dtu_15":"081f574122ef55fff1d1ba99aedd63c967c9de551e3a1f913a124a78f28845d3","d_dtu_23":"da4c571a77f34116593de6fa71c13d9edbbe99c1145e005c870f518b1d344567","d_dtu_24":"832cdedfb3f1f804de4d7e27e75e781778249e2e54a8d795a27a8479a7b2ead4","d_garden":"68f4cf1b6744873b5346a0675fa282b88766104fc49324d664ae53a73b5149a1","d_kitchen":"86bb210c8545c5aa8a937de50f81059ce7b5398e793198bfc6f32c456b86b57d","d_room":"bdb6d9c295b7602d9df338625212a3cee58403b06993d3e79ee994a7be3d37c4","d_scan105":"609cb1e165affc979f9c215fca613c3edfc536d71895fe332291a9d396e9d245","d_scan24":"1f935f5b56e83531a9394d89bd4e36f7bbd50076a4f390bbbff9f45c450253ea","d_scan63":"897fb61f50489df450e821af58568d23bd3b0f1f9d9342c13ada9dad0c1eb2b7","d_scan69":"96595dc1cc8925ca80a38b86d381dc5296fa7cd87cde43dd8bc4c096173f18bb","d_scan97":"8b1352baf51710bcc3e452c934a37523c9a5ef263a2382b68b34eb926f53b7cb","d_stump":"514670ef22cddf6645f7d324862f00a8a3bc3f853a4e061b71b5ffd4cb1a127c","garden":"754a0313bf49836068586de0d238e871f9c1cd904769d6dc9c0526bea8f3411b","horse":"d3925babc823dc9168f06302e8c0a8c6c0b51858243df307c903af4cb159101a","lounge":"21ecbbea00a40848127b08de1c9b66b00bd9336fa2d51c25594e40a2d656d704","room":"6c4b0a762196199e0aa26c5fe2c41ae0d431e61ed8ba977703cca23110ceeaf1","scan24":"48e1fd54c309d41e02ab99c58df2f8e0a59c00fea6cbb5f610802f46eb2322f8","scan97":"dce5895624f9bfc9140313474fd5c296392f36807a1cc1cfe2810d81f1d20c40","truck":"8ec88f4d4d25a332ac9533fa67c6b697f5d7d3948778da415de0d1fb543deded"},"v0.0-wb":{"bonsai":"564010a65bbc2855e74af94734e8fb7cb6a62eb4bbebb99fdf113cb68c6bf568","d_Barn":"aebb29885e5380e9f3c5e124bddc67edc8d8ddb7e3b62f03fe584eea1131d1c6","d_Catepillar":"e7fbd9faa7132234751f44e3a1e411e391cba21eaca19a1533359a2c24114564","d_Horse":"1bd4a0f2e48029de75cc571cf16c09ef4306bf35a8ab965a8e2867536ca47a76","d_Playground":"e0fc6880f85b39371993c1996a8a3874693c5133b43eefb0ff5152f61c3fc48b","d_Train":"f6de8696d142c9a9da12a65f62c0f457292062be157ceab5a61c25f462c9f386","d_Truck":"b80531f0df8a8652c3f294454048f2e9c4ca04d3ff2adb744592dcf547bb05d2","d_bicycle":"f12e6ba60fa0afe7b446a05bbd2956b63b05bf8ccb927c06123a647646fc42bc","d_bonsai":"a52fe01082f87399cb5ef0ca9fdd0a988061cf9f898446b8b0c07a94e8126a1e","d_dtu_15":"c6d486c9d32b78b195f250394fa0d14b9441037f7022f82aaf689d06cd77a2cc","d_dtu_23":"6e2c51922015a5351418ac603831c24fa22f70be2745cad3d92692a614262f36","d_dtu_24":"5790be79fd31a67d16a2f2e65b09fcde253797c1c476de790875da1a525d5ca7","d_garden":"98cbd0ad98f8cccbb84761274451d5027dec7f59afaf0307ec399f3da92649a5","d_kitchen":"4a14a5a9328df0b7f9f2b30dd884f6c91ea696d0bcd73549e2dd999ff2b242d8","d_room":"e84cb3f2adf2a179f6ca9ba135fb5e7424e7a1f4526caff3c860f7aeb79a59f4","d_scan105":"9a515463851bbba503597120f1a807d6dad2cef79429ddb0297bfa2c975e8752","d_scan24":"b5b2b6cfc20299c605a078948609355468e7e428f02945ac26392bef70efd2e4","d_scan63":"66732207f71b58d3923f2c5e994be2a106e50aea8deb13a660b97bb477795d3e","d_scan69":"7d0131f1540a865e8dd92d91e8769290da32e511b7790dad1b3fa9ffe0a03641","d_scan97":"47e378b1333c41124dfed419a92d46308e37ba1caf42b7bd9c8f72a1c0fd29ef","d_stump":"695db07562e820159116d997480eabba82ce3c4e3be742c8c5fdb7f48b23d25c","garden":"e86ac6c2c07632527e334ecbe7d1a5753d685ad4dc9f3dea88796b0fdadd419c","horse":"9a7d7de21c7b2036e0876ea55dda21dbc95b635d65a77032534629418faa3e92","lounge":"cef6d4459bec383085d78b3aeb0e04a5f6301fde5f576f955b961163ef4f19d8","room":"b48f6c458d135173bbdfb4e393cb99c2d7654364ac700940727c2ab89243cd9d","scan24":"bf6620d7633a373554756731b127c7f44de14552f3f641c9d5b10540a5a10887","scan97":"4dee77858365eb24092a2fdf0e42448c3db30bc1bfbf4ddbdc32d41791b7154d","truck":"38a02b15d6d50e8e5ee8f61dd58a6739025a9d344f9f4f044e87026dadbbcc09"}});
 const previous=(sc,sha)=>!!sha&&pinned['v0.0-wb'][sc]===sha;
 function historical(row){
   if(!row||row.teacher!=='sam2'||!previous(row.scene,row.synapseSha||row.weightsSha)||
      [row.synapseSha,row.weightsSha,row.result?.networkSha].some(x=>x&&!previous(row.scene,x)))return row;
   if(String(row.decoder||row.variant||row.release).toLowerCase()!=='v0.1-m')return row;
   const next={...row,decoder:'v0.0-wb'};
   for(const key of ['gate','variant','instanceRelease','release','mode'])if(row[key]?.toLowerCase?.()==='v0.1-m')next[key]='V0.0-WB';
   return next
 }
 function graph(sc,request=key()){
   const m=modes[request];
   if(!m.joint)return GSN29.w14[sc];
   const p=typeof Joint01!=='undefined'&&Joint01[request]?.[sc];
   const f=surface(sc)||BOOT.packs[sc+'-sam2'];
   if(!p||!f||p.mode!==(m.direct?'direct01':'joint01')||p.scene!==sc||p.version!==request||p.n!==f.n||p.sha!==p.graphSha||
       (m.direct?previous(sc,p.sha)||p.sha===pinned['v0.1'][sc]:p.sha!==pinned[request][sc])||
       (surface(sc)&&(p.xyzSha!==f.xyzSha||p.geometrySha!==f.geometrySha))||
       !/^[a-f0-9]{64}$/.test(p.sha))throw Error(m.name+' 当前场景权重缺失或不匹配');
   return p
 }
 return {modes,key,now,surface,graph,previous,historical}
})();
