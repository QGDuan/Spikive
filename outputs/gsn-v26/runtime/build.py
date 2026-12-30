"""Build a geometry-only picker from the verified native V24 BVH implementation."""
import subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
src=(P.parent/'ref24/code/upstream/picker.cpp').read_text().replace('#include <node_api.h>','')
body=src.split('static void require(napi_status')[0]
start=src.index('        data->field.reserve(N);\n        for(size_t i=0;i<N;i++){\n            const auto*p=b+40*i;')
body+='''extern "C" Tree* spatial(unsigned long N,const uint8_t *b){
 try{
    std::unique_ptr<Tree> data=std::make_unique<Tree>();
    {
'''+src[start:src.index('    if(!data->field.empty())',start)]+'''
    if(!data->field.empty())data->build(0,data->field.size());
    return data.release();
 }catch(...){return nullptr;}
}
extern "C" void release(Tree* field){delete field;}
extern "C" int screen(Tree* field, const double*ray){
 try{return field->query(Camera(ray),false).id;}
 catch(...){return -2;}
}
'''
(P/'ray.cpp').write_text(body)
subprocess.run(['g++','-O3','-ffp-contract=off','-fPIC','-shared','-std=c++17',str(P/'ray.cpp'),'-o',str(P/'ray.so')],check=True)
