/* Pure-C bounded protobuf reader, inspired by lw.PPOCR.Vulkan (Apache-2.0).
 * Targets our existing NCHW semantic IR, preserving LWM compatibility. */
#include "session_internal.h"
#include "lwm_read.h"
#include "operator_internal.h"
#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define OX_MAX_VALUES 16384u
#define OX_MAX_NODES 8192u
#define OX_MAX_ATTRS 16u
#define OX_MAX_BYTES LW_ONNX_MAX_BYTES
#define OX_NONE UINT32_MAX
/* Double controls may be folded exactly without adding a runtime tensor type. */
#define OX_CONTROL_F64 11u
typedef struct ox_reader { const uint8_t* p; const uint8_t* end; } ox_reader;
typedef struct ox_attr {
    char name[64], string[128];
    int64_t ints[8], i;
    uint32_t count, type;
    float f;
    ox_reader tensor;
} ox_attr;
typedef struct ox_value {
    char* name;
    uint32_t alias, defined, constant, ready, metadata, used, index, first_rank;
    lw_runtime_tensor shape;
    int32_t first[8], dynamic[8];
    const uint8_t* raw;
    uint8_t* owned;
    size_t bytes;
    int64_t controls[8];
    uint8_t control_input_axes[8];
    uint32_t control_tensor[8];
    uint32_t control_count;
    uint8_t graph_input, graph_output, shape_folded;
} ox_value;
typedef struct ox_node {
    char op[48];
    uint32_t inputs[8], output, count, attr_count, emitted, indices_output;
    ox_attr attrs[OX_MAX_ATTRS];
    uint8_t params[136];
    uint32_t param_size, lowered_count, resize_reference;
    uint16_t opcode;
    uint8_t gemm_product, gemm_bias, split_index, split_count;
} ox_node;
typedef struct ox_graph {
    ox_value* values;
    ox_node* nodes;
    uint32_t value_count, node_count, value_capacity, node_capacity, input_count, output_count, opset;
    uint32_t inputs[8];
    uint32_t outputs[8];
    size_t names_bytes;
    uint64_t constant_bytes;
    lw_runtime_tensor declared_outputs[8];
    jmp_buf* escape;
    lw_error* error;
    const ox_node* lowering;
    lw_status status;
} ox_graph;
/* All parse failures unwind to one cleanup point. Buffers tracked in ox_graph
 * remain owned there until normalization succeeds; no partial model escapes. */
#if defined(_MSC_VER)
__declspec(noreturn)
#else
_Noreturn
#endif
static void ox_bad(ox_graph* g,lw_status status,const char* message) {
    char detail[256];
    if(g->lowering!=NULL) {
        const ox_value* output=&g->values[g->lowering->output];
        (void)snprintf(detail,sizeof(detail),"%.139s (%.40s -> %.66s)",message,g->lowering->op,
                       output->name==NULL?"unnamed":output->name);
        message=detail;
    }
    g->status=status; lw_set_error(g->error,status,message); longjmp(*g->escape,1);
}
#define OX_REQUIRE(g,c,m) do { if(!(c)) ox_bad((g),LW_STATUS_INVALID_FORMAT,(m)); } while(0)
static uint64_t ox_var(ox_graph* g,ox_reader* r) {
    uint64_t v=0u; unsigned i;
    for(i=0u;i<10u;++i) {
        uint8_t b;
        OX_REQUIRE(g,r->p!=r->end,"ONNX truncated varint"); b=*r->p++;
        OX_REQUIRE(g,i!=9u || b<=1u,"ONNX varint overflow");
        v|=(uint64_t)(b&127u)<<(7u*i);
        if((b&128u)==0u) return v;
    }
    ox_bad(g,LW_STATUS_INVALID_FORMAT,"ONNX invalid varint");
}
static ox_reader ox_child(ox_graph* g,ox_reader* r) {
    uint64_t n=ox_var(g,r); ox_reader c;
    OX_REQUIRE(g,n<=(uint64_t)(r->end-r->p),"ONNX length exceeds message");
    c.p=r->p; c.end=r->p+(size_t)n; r->p=c.end; return c;
}
static uint32_t ox_fixed(ox_graph* g,ox_reader* r) {
    uint32_t v; OX_REQUIRE(g,r->end-r->p>=4,"ONNX truncated fixed32");
    v=lwm_read_u32(r->p); r->p+=4; return v;
}
static int ox_tag(ox_graph* g,ox_reader* r,unsigned* f,unsigned* w) {
    uint64_t t; if(r->p==r->end) return 0; t=ox_var(g,r);
    OX_REQUIRE(g,t<=UINT32_MAX && (t>>3u)!=0u,"ONNX invalid tag");
    *f=(unsigned)(t>>3u); *w=(unsigned)(t&7u); return 1;
}
static void ox_skip(ox_graph* g,ox_reader* r,unsigned w) {
    if(w==0u) { (void)ox_var(g,r); return; }
    if(w==2u) { (void)ox_child(g,r); return; }
    if(w==1u || w==5u) {
        size_t n=w==1u?8u:4u;
        OX_REQUIRE(g,(size_t)(r->end-r->p)>=n,"ONNX truncated fixed field"); r->p+=n; return;
    }
    ox_bad(g,LW_STATUS_INVALID_FORMAT,"ONNX unsupported wire type");
}
static void ox_string(ox_graph* g,ox_reader* r,char* dst,size_t cap) {
    ox_reader c=ox_child(g,r); size_t n=(size_t)(c.end-c.p);
    OX_REQUIRE(g,n<cap && memchr(c.p,0,n)==NULL,"ONNX invalid/oversized string");
    memcpy(dst,c.p,n); dst[n]=0;
}
static uint32_t ox_value_id(ox_graph* g,const char* name) {
    uint32_t i; size_t n=strlen(name)+1u;
    OX_REQUIRE(g,n>1u,"ONNX empty tensor name");
    for(i=0u;i<g->value_count;++i)
        if(g->values[i].name!=NULL && strcmp(g->values[i].name,name)==0) return i;
    OX_REQUIRE(g,g->value_count<g->value_capacity && n<=8u*1024u*1024u-g->names_bytes,"ONNX name budget");
    i=g->value_count++; g->values[i].name=(char*)malloc(n);
    if(g->values[i].name==NULL) ox_bad(g,LW_STATUS_OUT_OF_MEMORY,"ONNX name allocation");
    memcpy(g->values[i].name,name,n); g->names_bytes+=n; g->values[i].alias=OX_NONE; return i;
}
static uint32_t ox_root(ox_graph* g,uint32_t id) {
    uint32_t steps=0u;
    while(g->values[id].alias!=OX_NONE) {
        OX_REQUIRE(g,++steps<=g->value_count,"ONNX Identity cycle"); id=g->values[id].alias;
    }
    return id;
}
static void ox_put16(uint8_t* p,uint16_t v) { p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); }
static void ox_put32(uint8_t* p,uint32_t v) { unsigned i; for(i=0u;i<4u;++i) p[i]=(uint8_t)(v>>(8u*i)); }
static void ox_put64(uint8_t* p,uint64_t v) { unsigned i; for(i=0u;i<8u;++i) p[i]=(uint8_t)(v>>(8u*i)); }
static void ox_float(uint8_t* p,float v) { uint32_t b; memcpy(&b,&v,4u); ox_put32(p,b); }
static uint32_t ox_dtype(ox_graph* g,uint32_t t) {
    if(t==1u) return LW_DTYPE_F32;
    if(t==6u) return LW_DTYPE_I32;
    if(t==7u) return LW_DTYPE_I64;
    if(t==2u || t==9u) return LW_DTYPE_U8;
    ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX unsupported dtype");
}
/* Initializers borrow raw bytes during import. Only typed payloads need a
 * temporary allocation; the normalized IR owns its final aligned copy. */
static void ox_tensor(ox_graph* g,ox_reader r,uint32_t output) {
    char name[4097]={0}; int32_t dims[8]={0};
    uint32_t rank=0u,type=0u,id,i; const uint8_t* raw=NULL;
    ox_reader typed={NULL,NULL}; unsigned typed_field=0u,f,w;
    size_t raw_size=0u; uint64_t count=1u,bytes; ox_value* v;
    while(ox_tag(g,&r,&f,&w)) {
        if(f==1u && (w==0u || w==2u)) {
            ox_reader c=w==2u?ox_child(g,&r):r;
            while(c.p!=c.end) {
                uint64_t d=ox_var(g,&c);
                OX_REQUIRE(g,rank<8u && d<=INT32_MAX,"ONNX initializer dimensions");
                dims[rank++]=(int32_t)d;
                if(w==0u) break;
            }
            if(w==0u) r=c;
        } else if(f==2u && w==0u) {
            uint64_t d=ox_var(g,&r);
            OX_REQUIRE(g,type==0u && d<=UINT32_MAX,"ONNX duplicate/invalid dtype"); type=(uint32_t)d;
        } else if(f==8u && w==2u) ox_string(g,&r,name,sizeof(name));
        else if(f==9u && w==2u) {
            ox_reader c=ox_child(g,&r);
            OX_REQUIRE(g,raw==NULL,"ONNX duplicate raw_data"); raw=c.p; raw_size=(size_t)(c.end-c.p);
        } else if((f==4u || f==5u || f==7u || f==10u) && w==2u) {
            OX_REQUIRE(g,typed.p==NULL,"ONNX repeated typed payload");
            typed=ox_child(g,&r); typed_field=f;
        } else if(f==14u && w==0u) {
            OX_REQUIRE(g,ox_var(g,&r)==0u,"ONNX external tensor data unsupported");
        } else if(f==13u || f==14u)
            ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX external tensor data unsupported");
        else ox_skip(g,&r,w);
    }
    id=output==OX_NONE?ox_value_id(g,name):output; v=&g->values[id];
    OX_REQUIRE(g,!v->defined,"ONNX duplicate initializer/producer");
    v->defined=1u; v->constant=1u;
    v->shape.dtype=type==OX_CONTROL_F64?OX_CONTROL_F64:ox_dtype(g,type);
    v->shape.rank=rank;
    memcpy(v->shape.dimensions,dims,sizeof(dims));
    for(i=0u;i<rank;++i) {
        OX_REQUIRE(g,dims[i]==0 || count<=OX_MAX_BYTES/(uint32_t)dims[i],"ONNX tensor overflow");
        count*=(uint32_t)dims[i];
    }
    bytes=count*((type==7u || type==OX_CONTROL_F64)?8u:(type==2u || type==9u)?1u:4u);
    OX_REQUIRE(g,bytes<=OX_MAX_BYTES && bytes<=OX_MAX_BYTES-g->constant_bytes,"ONNX constant budget");
    g->constant_bytes+=bytes; v->bytes=(size_t)bytes;
    if(raw!=NULL) {
        OX_REQUIRE(g,typed.p==NULL && raw_size==v->bytes,"ONNX raw tensor size mismatch"); v->raw=raw;
    } else if(bytes!=0u) {
        size_t j;
        OX_REQUIRE(g,typed.p!=NULL,"ONNX missing tensor data");
        v->owned=(uint8_t*)malloc(v->bytes);
        if(v->owned==NULL) ox_bad(g,LW_STATUS_OUT_OF_MEMORY,"ONNX tensor allocation");
        v->raw=v->owned;
        for(j=0u;j<(size_t)count;++j) {
            if(type==1u) {
                OX_REQUIRE(g,typed_field==4u,"ONNX float payload mismatch");
                ox_put32(v->owned+j*4u,ox_fixed(g,&typed));
            } else if(type==OX_CONTROL_F64) {
                OX_REQUIRE(g,typed_field==10u && typed.end-typed.p>=8,"ONNX double payload mismatch");
                memcpy(v->owned+j*8u,typed.p,8u);
                typed.p+=8u;
            } else {
                uint64_t x;
                OX_REQUIRE(g,typed_field==(type==7u?7u:5u),"ONNX integer payload mismatch");
                x=ox_var(g,&typed);
                if(type==7u) ox_put64(v->owned+j*8u,x);
                else if(type==2u || type==9u) {
                    OX_REQUIRE(g,x<=(type==9u?1u:UINT8_MAX),"ONNX byte tensor payload overflow");
                    v->owned[j]=(uint8_t)x;
                } else {
                    OX_REQUIRE(g,(int64_t)x>=INT32_MIN && (int64_t)x<=INT32_MAX,
                               "ONNX int32 payload overflow");
                    ox_put32(v->owned+j*4u,(uint32_t)x);
                }
            }
        }
        OX_REQUIRE(g,typed.p==typed.end,"ONNX surplus typed data");
    }
    if(type==1u) {
        size_t j;
        for(j=0u;j<v->bytes;j+=4u) {
            /* IEEE infinities are valid masks, including the V4 anchor mask. */
            uint32_t magnitude=lwm_read_u32(v->raw+j)&UINT32_C(0x7fffffff);
            OX_REQUIRE(g,magnitude<=UINT32_C(0x7f800000),"ONNX NaN constant");
        }
    }
    if((type==6u || type==7u) && count<=8u) {
        v->metadata=1u; v->control_count=(uint32_t)count;
        for(i=0u;i<(uint32_t)count;++i)
            v->controls[i]=type==7u?(int64_t)lwm_read_u64(v->raw+i*8u):(int32_t)lwm_read_u32(v->raw+i*4u);
    }
    if(type==OX_CONTROL_F64) {
        OX_REQUIRE(g,count<=8u,"ONNX double tensor requires bounded shape controls");
        v->metadata=1u; v->control_count=(uint32_t)count;
        for(i=0u;i<(uint32_t)count;++i) {
            uint64_t bits=lwm_read_u64(v->raw+i*8u);
            double value;
            memcpy(&value,&bits,sizeof(value));
            OX_REQUIRE(g,isfinite(value) && value>=-0x1p53 && value<=0x1p53 &&
                       trunc(value)==value,"ONNX double control must be an exact small integer");
            v->controls[i]=(int64_t)value;
        }
    }
}
static void ox_attribute(ox_graph* g,ox_reader r,ox_attr* a) {
    unsigned f,w;
    while(ox_tag(g,&r,&f,&w)) {
        if(f==1u && w==2u) ox_string(g,&r,a->name,sizeof(a->name));
        else if(f==20u && w==0u) {
            uint64_t t=ox_var(g,&r); OX_REQUIRE(g,t<=UINT32_MAX,"ONNX attribute type overflow"); a->type=(uint32_t)t;
        } else if(f==2u && w==5u) {
            uint32_t b=ox_fixed(g,&r); memcpy(&a->f,&b,4u);
            OX_REQUIRE(g,isfinite(a->f),"ONNX nonfinite attribute");
        } else if(f==3u && w==0u) a->i=(int64_t)ox_var(g,&r);
        else if(f==4u && w==2u) ox_string(g,&r,a->string,sizeof(a->string));
        else if(f==8u && (w==0u || w==2u)) {
            ox_reader c=w==2u?ox_child(g,&r):r;
            while(c.p!=c.end) {
                OX_REQUIRE(g,a->count<8u,"ONNX attribute list budget");
                a->ints[a->count++]=(int64_t)ox_var(g,&c);
                if(w==0u) break;
            }
            if(w==0u) r=c;
        } else if(f==5u && w==2u) {
            OX_REQUIRE(g,a->tensor.p==NULL,"ONNX duplicate tensor attribute");
            a->tensor=ox_child(g,&r);
        } else if(f==5u || f==6u || f==10u || f==11u)
            ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX tensor/graph attribute unsupported");
        else ox_skip(g,&r,w);
    }
    OX_REQUIRE(g,a->name[0]!=0 && ((a->type==4u && a->tensor.p!=NULL) ||
               (a->tensor.p==NULL && (a->type==1u || a->type==2u || a->type==3u || a->type==7u))),
               "ONNX unsupported attribute type");
}
static void ox_parse_node(ox_graph* g,ox_reader r) {
    unsigned f,w; char name[4097]; ox_node* n; uint32_t i, output_count=0u, outputs[8];
    OX_REQUIRE(g,g->node_count<g->node_capacity,"ONNX node budget");
    n=&g->nodes[g->node_count++]; n->output=OX_NONE;
    while(ox_tag(g,&r,&f,&w)) {
        if(f==1u && w==2u) {
            OX_REQUIRE(g,n->count<8u,"ONNX input arity budget");
            ox_string(g,&r,name,sizeof(name)); n->inputs[n->count++]=name[0]==0?OX_NONE:ox_value_id(g,name);
        } else if(f==2u && w==2u) {
            OX_REQUIRE(g,output_count<8u,"ONNX node output budget");
            ox_string(g,&r,name,sizeof(name));
            outputs[output_count++]=ox_value_id(g,name);
        } else if(f==4u && w==2u) ox_string(g,&r,n->op,sizeof(n->op));
        else if(f==5u && w==2u) {
            OX_REQUIRE(g,n->attr_count<OX_MAX_ATTRS,"ONNX attribute budget");
            ox_attribute(g,ox_child(g,&r),&n->attrs[n->attr_count]);
            for(i=0u;i<n->attr_count;++i)
                OX_REQUIRE(g,strcmp(n->attrs[i].name,n->attrs[n->attr_count].name)!=0,"ONNX duplicate attribute");
            ++n->attr_count;
        } else if(f==7u && w==2u) {
            ox_string(g,&r,name,sizeof(name));
            OX_REQUIRE(g,name[0]==0 || strcmp(name,"ai.onnx")==0,"ONNX custom domain");
        } else ox_skip(g,&r,w);
    }
    if(output_count!=0u) n->output=outputs[0];
    if(strcmp(n->op,"Split")==0) {
        OX_REQUIRE(g,output_count!=0u && n->count==2u &&
                     output_count-1u<=g->node_capacity-g->node_count,"ONNX Split arity or budget");
        for(i=0u;i<output_count;++i) {
            ox_node* part=i==0u?n:&g->nodes[g->node_count++];
            OX_REQUIRE(g,!g->values[outputs[i]].defined,"ONNX duplicate Split producer");
            g->values[outputs[i]].defined=1u;
            if(i!=0u) *part=*n;
            part->output=outputs[i];
            part->split_count=(uint8_t)output_count;
            part->split_index=(uint8_t)i;
        }
        return;
    }
    if(strcmp(n->op,"TopK")==0) {
        OX_REQUIRE(g,output_count==2u && outputs[0]!=outputs[1] &&
                   !g->values[outputs[1]].defined,"ONNX TopK requires two distinct outputs");
        n->indices_output=outputs[1];
        g->values[outputs[1]].defined=1u;
    } else if(output_count>1u) {
        char message[112];
        (void)snprintf(message,sizeof(message),"ONNX %s multiple node outputs unsupported",n->op);
        ox_bad(g,LW_STATUS_UNSUPPORTED,message);
    }
    if(strcmp(n->op,"Constant")==0) {
        OX_REQUIRE(g,n->output!=OX_NONE && n->count==0u && n->attr_count==1u &&
                   n->attrs[0].type==4u && strcmp(n->attrs[0].name,"value")==0,
                   "ONNX Constant requires one tensor value");
        ox_tensor(g,n->attrs[0].tensor,n->output);
        return;
    }
    OX_REQUIRE(g,n->op[0]!=0 && n->output!=OX_NONE && n->count!=0u,"ONNX incomplete node");
    for(i=0u;i<n->attr_count;++i)
        OX_REQUIRE(g,n->attrs[i].tensor.p==NULL || strcmp(n->op,"ConstantOfShape")==0,
                   "ONNX tensor attribute requires a constant operator");
    OX_REQUIRE(g,!g->values[n->output].defined,"ONNX duplicate producer"); g->values[n->output].defined=1u;
    if(strcmp(n->op,"Gemm")==0) {
        uint32_t product, output=n->output, bias=n->count==3u?n->inputs[2]:OX_NONE;
        OX_REQUIRE(g,n->count==2u || n->count==3u,"ONNX Gemm arity");
        for(i=0u;i<n->attr_count;++i) {
            const ox_attr* attr=&n->attrs[i];
            OX_REQUIRE(g,((strcmp(attr->name,"alpha")==0 || strcmp(attr->name,"beta")==0) &&
                         attr->type==1u && attr->f==1.0f) ||
                         ((strcmp(attr->name,"transA")==0 || strcmp(attr->name,"transB")==0) &&
                         attr->type==2u && attr->i==0),
                         "ONNX Gemm requires unit scaling and untransposed inputs");
        }
        memcpy(n->op,"MatMul",sizeof("MatMul"));
        n->count=2u;
        n->attr_count=0u;
        n->gemm_product=1u;
        if(bias!=OX_NONE) {
            ox_node* add;
            OX_REQUIRE(g,g->node_count<g->node_capacity && g->value_count<g->value_capacity,
                       "ONNX Gemm lowering budget");
            product=g->value_count++;
            g->values[product].alias=OX_NONE;
            g->values[product].defined=1u;
            n->output=product;
            add=&g->nodes[g->node_count++];
            memcpy(add->op,"Add",sizeof("Add"));
            add->inputs[0]=product;
            add->inputs[1]=bias;
            add->count=2u;
            add->output=output;
            add->gemm_bias=1u;
        }
    }
}
static void ox_shape_proto(ox_graph* g,ox_reader r,lw_runtime_tensor* t) {
    unsigned f,w;
    while(ox_tag(g,&r,&f,&w)) {
        if(f==1u && w==2u) {
            ox_reader d=ox_child(g,&r); unsigned df,dw; int32_t v=-1;
            OX_REQUIRE(g,t->rank<8u,"ONNX input rank budget");
            while(ox_tag(g,&d,&df,&dw)) {
                if(df==1u && dw==0u) {
                    uint64_t x=ox_var(g,&d);
                    OX_REQUIRE(g,x<=INT32_MAX,"ONNX input dimension overflow"); v=x==0u?-1:(int32_t)x;
                } else ox_skip(g,&d,dw);
            }
            t->dimensions[t->rank++]=v;
        } else ox_skip(g,&r,w);
    }
}
static uint32_t ox_value_info(ox_graph* g,ox_reader r,int input) {
    unsigned f,w; char name[4097]={0}; lw_runtime_tensor t; uint32_t id;
    memset(&t,0,sizeof(t));
    while(ox_tag(g,&r,&f,&w)) {
        if(f==1u && w==2u) ox_string(g,&r,name,sizeof(name));
        else if(f==2u && w==2u) {
            ox_reader type=ox_child(g,&r); unsigned tf,tw;
            while(ox_tag(g,&type,&tf,&tw)) {
                if(tf==1u && tw==2u) {
                    ox_reader tensor=ox_child(g,&type); unsigned vf,vw;
                    while(ox_tag(g,&tensor,&vf,&vw)) {
                        if(vf==1u && vw==0u) {
                            uint64_t dtype=ox_var(g,&tensor);
                            OX_REQUIRE(g,dtype<=UINT32_MAX,"ONNX ValueInfo dtype overflow");
                            t.dtype=ox_dtype(g,(uint32_t)dtype);
                        }
                        else if(vf==2u && vw==2u) ox_shape_proto(g,ox_child(g,&tensor),&t);
                        else ox_skip(g,&tensor,vw);
                    }
                } else ox_skip(g,&type,tw);
            }
        } else ox_skip(g,&r,w);
    }
    id=ox_value_id(g,name);
    if(input) {
        OX_REQUIRE(g,t.dtype==LW_DTYPE_F32 && (t.dimensions[0]==-1 || t.dimensions[0]==1) &&
            ((t.rank==4u && t.dimensions[1]==3) || (t.rank==2u && t.dimensions[1]==2)),
            "ONNX requires batch-one NCHW image or two-value metadata input");
        OX_REQUIRE(g,!g->values[id].defined,"ONNX initializer-as-input unsupported");
        g->values[id].defined=1u; g->values[id].shape=t; g->values[id].graph_input=1u;
    } else {
        OX_REQUIRE(g,t.dtype!=0u,"ONNX output type is required");
        g->declared_outputs[g->output_count]=t;
    }
    return id;
}
static void ox_slanet_weights(ox_graph* g, ox_reader graph, uint8_t* decoder, uint32_t bytes) {
    static const struct { const char* name; uint32_t elements; } weights[] = {
        {"linear_0.w_0",96u*256u}, {"linear_1.w_0",256u*256u},
        {"linear_1.b_0",256u}, {"linear_2.w_0",256u},
        {"Transpose.3",146u*768u}, {"gru_cell_0.b_0",768u},
        {"Transpose.5",256u*768u}, {"gru_cell_0.b_1",768u},
        {"linear_3.w_0",256u*256u}, {"linear_3.b_0",256u},
        {"linear_4.w_0",256u*50u}, {"linear_4.b_0",50u},
        {"linear_5.w_0",256u*256u}, {"linear_5.b_0",256u},
        {"linear_6.w_0",256u*8u}, {"linear_6.b_0",8u}
    };
    ox_reader body={NULL,NULL};
    const uint8_t* payloads[16]={0};
    unsigned f,w;
    uint32_t i,offset=12u;
    while(ox_tag(g,&graph,&f,&w)) {
        if(f==1u && w==2u) {
            ox_reader node=ox_child(g,&graph), attribute={NULL,NULL};
            char op[48]={0};
            while(ox_tag(g,&node,&f,&w)) {
                if(f==4u && w==2u) ox_string(g,&node,op,sizeof(op));
                else if(f==5u && w==2u) attribute=ox_child(g,&node);
                else ox_skip(g,&node,w);
            }
            if(strcmp(op,"Loop")!=0) continue;
            OX_REQUIRE(g,body.p==NULL && attribute.p!=NULL,"SLANet requires one decoder Loop");
            while(ox_tag(g,&attribute,&f,&w)) {
                if(f==6u && w==2u) body=ox_child(g,&attribute);
                else ox_skip(g,&attribute,w);
            }
        } else ox_skip(g,&graph,w);
    }
    OX_REQUIRE(g,body.p!=NULL,"SLANet decoder Loop body is missing");
    while(ox_tag(g,&body,&f,&w)) {
        if(f==5u && w==2u) {
            ox_reader tensor=ox_child(g,&body), raw={NULL,NULL};
            char name[128]={0};
            uint32_t dtype=0u;
            while(ox_tag(g,&tensor,&f,&w)) {
                if(f==2u && w==0u) dtype=(uint32_t)ox_var(g,&tensor);
                else if(f==8u && w==2u) ox_string(g,&tensor,name,sizeof(name));
                else if(f==9u && w==2u) raw=ox_child(g,&tensor);
                else ox_skip(g,&tensor,w);
            }
            for(i=0u;i<sizeof(weights)/sizeof(weights[0]);++i) {
                if(strcmp(name,weights[i].name)!=0) continue;
                OX_REQUIRE(g,payloads[i]==NULL && dtype==1u && raw.p!=NULL &&
                           (size_t)(raw.end-raw.p)==weights[i].elements*4u,"invalid SLANet decoder tensor");
                payloads[i]=raw.p;
                break;
            }
        } else ox_skip(g,&body,w);
    }
    memcpy(decoder,"LWSL",4u);
    ox_put32(decoder+4u,1u);
    ox_put32(decoder+8u,bytes-12u);
    for(i=0u;i<sizeof(weights)/sizeof(weights[0]);++i) {
        uint32_t size=weights[i].elements*4u;
        OX_REQUIRE(g,payloads[i]!=NULL && size<=bytes-offset,"SLANet decoder weight is missing");
        memcpy(decoder+offset,payloads[i],size);
        offset+=size;
    }
    OX_REQUIRE(g,offset==bytes,"SLANet decoder weight size mismatch");
}

static void ox_parse_graph(ox_graph* g,ox_reader r,int slanet) {
    unsigned f,w;
    const uint32_t feature=slanet?ox_value_id(g,"p2o.pd_op.transpose.0.0"):OX_NONE;
    while(ox_tag(g,&r,&f,&w)) {
        if(f==1u && w==2u) {
            ox_reader node=ox_child(g,&r);
            if(!slanet || !g->values[feature].defined) ox_parse_node(g,node);
        }
        else if(f==5u && w==2u) ox_tensor(g,ox_child(g,&r),OX_NONE);
        else if(f==11u && w==2u) {
            OX_REQUIRE(g,g->input_count<8u,"ONNX graph input budget");
            g->inputs[g->input_count++]=ox_value_info(g,ox_child(g,&r),1);
        } else if(!slanet && f==12u && w==2u) {
            OX_REQUIRE(g,g->output_count<8u,"ONNX graph output budget");
            g->outputs[g->output_count]=ox_value_info(g,ox_child(g,&r),0);
            ++g->output_count;
        } else if(f==15u) ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX sparse initializers unsupported");
        else ox_skip(g,&r,w);
    }
    if(slanet) {
        OX_REQUIRE(g,g->values[feature].defined,"SLANet encoder output is missing");
        g->outputs[0]=feature;
        g->output_count=1u;
        g->declared_outputs[0].dtype=LW_DTYPE_F32;
        g->declared_outputs[0].rank=3u;
        g->declared_outputs[0].dimensions[0]=1;
        g->declared_outputs[0].dimensions[1]=-1;
        g->declared_outputs[0].dimensions[2]=96;
    }
}
static ox_attr* ox_attr_find(ox_node* n,const char* name) {
    uint32_t i; for(i=0u;i<n->attr_count;++i) if(strcmp(n->attrs[i].name,name)==0) return &n->attrs[i];
    return NULL;
}
static int32_t ox_int(ox_graph* g,ox_node* n,const char* name,int32_t fallback) {
    ox_attr* a=ox_attr_find(n,name);
    if(a==NULL) return fallback;
    OX_REQUIRE(g,a->type==2u && a->i>=INT32_MIN && a->i<=INT32_MAX,"ONNX integer attribute invalid");
    return (int32_t)a->i;
}
static void ox_list(ox_graph* g,ox_node* n,const char* name,uint8_t* p,uint32_t count,int32_t fallback) {
    ox_attr* a=ox_attr_find(n,name); uint32_t i;
    OX_REQUIRE(g,a==NULL || (a->type==7u && a->count==count),"ONNX list attribute length invalid");
    for(i=0u;i<count;++i) {
        int64_t x=a==NULL?fallback:a->ints[i];
        OX_REQUIRE(g,x>=INT32_MIN && x<=INT32_MAX,"ONNX list attribute overflow");
        ox_put32(p+4u*i,(uint32_t)(int32_t)x);
    }
}
static float ox_fattr(ox_graph* g,ox_node* n,const char* name,float fallback) {
    ox_attr* a=ox_attr_find(n,name);
    OX_REQUIRE(g,a==NULL || a->type==1u,"ONNX float attribute invalid");
    return a==NULL?fallback:a->f;
}
static void ox_axes(ox_graph* g,ox_node* n,const char* name,uint32_t offset) {
    ox_attr* a=ox_attr_find(n,name); uint32_t count=a==NULL?0u:a->count;
    ox_put16(n->params+2u,(uint16_t)count);
    if(count!=0u) ox_list(g,n,name,n->params+offset,count,0);
}
static uint16_t ox_opcode(const char* name) {
    static const char* const ops[]={"","Conv","Add","Mul","Div","Erf","HardSigmoid",
        "BatchNormalization","ReduceMean","Relu","AveragePool","Squeeze","Transpose",
        "Unsqueeze","MatMul","Softmax","Reshape","Concat","ConvTranspose","MaxPool",
        "Resize","Sigmoid","Sub","Sqrt","Pow","Slice","GridSample","","Pad","PRelu","HardSwish","TopK",
        "LayerNormalization","Expand","Cast","Where","ReduceMax","ReduceMin","ReduceSum","Range","Tile","GatherND","Greater","Floor","Log","Clip","","Einsum","Max","Mod","ScatterND",
        "ArgMax","Abs","Neg","Less"};
    uint16_t i; for(i=1u;i<sizeof(ops)/sizeof(ops[0]);++i) if(ops[i][0]!=0 && strcmp(name,ops[i])==0) return i;
    if(strcmp(name,"GlobalAveragePool")==0) return 8u;
    return 0u;
}
static void ox_slice_params(ox_graph* g,ox_node* n,ox_value** in) {
    uint32_t count,i,j;
    if(n->count==1u) {
        ox_attr* a=ox_attr_find(n,"starts");
        OX_REQUIRE(g,a!=NULL && a->count!=0u && ox_attr_find(n,"ends")!=NULL,"ONNX Slice controls missing");
        count=a->count;
        ox_list(g,n,"starts",n->params+4u,count,0); ox_list(g,n,"ends",n->params+36u,count,0);
        ox_list(g,n,"steps",n->params+100u,count,1);
        if(ox_attr_find(n,"axes")!=NULL) ox_list(g,n,"axes",n->params+68u,count,0);
        else for(i=0u;i<count;++i) ox_put32(n->params+68u+i*4u,i);
    } else {
        OX_REQUIRE(g,n->count>=3u && in[1]->metadata && in[2]->metadata,"ONNX Slice constant controls");
        count=in[1]->control_count;
        OX_REQUIRE(g,count!=0u && count==in[2]->control_count,"ONNX Slice controls mismatch");
        for(j=0u;j<4u;++j) for(i=0u;i<count;++i) {
            int64_t x=j==2u?(int64_t)i:1;
            if(j+1u<n->count) {
                OX_REQUIRE(g,in[j+1u]->metadata && in[j+1u]->control_count==count,"ONNX Slice controls invalid");
                x=in[j+1u]->controls[i];
            }
            if(x>INT32_MAX) x=INT32_MAX;
            if(x<INT32_MIN) x=INT32_MIN;
            ox_put32(n->params+4u+j*32u+i*4u,(uint32_t)(int32_t)x);
        }
    }
    ox_put16(n->params+2u,(uint16_t)count); n->param_size=136u; n->lowered_count=1u;
}
static void ox_params(ox_graph* g,ox_node* n,ox_value** in) {
    uint16_t op=n->opcode; uint8_t* p=n->params;
    memset(p,0,sizeof(n->params)); n->param_size=0u; n->lowered_count=n->count; ox_put16(p,1u);
    if(op==50u) {
        ox_attr* reduction=ox_attr_find(n,"reduction");
        OX_REQUIRE(g,reduction==NULL || strcmp(reduction->string,"none")==0,
                   "ONNX ScatterND reduction unsupported");
    } else if(op==49u) {
        int32_t fmod=ox_int(g,n,"fmod",0);
        if(fmod==1 && in[0]->shape.dtype==LW_DTYPE_F32 && in[1]->shape.dtype==LW_DTYPE_F32)
            n->opcode=LW_OP_F32_MOD;
        else OX_REQUIRE(g,fmod==0,"ONNX Mod requires integer modulo or floating point fmod");
    } else if(op==LW_OP_ARGMAX) {
        int32_t keep=ox_int(g,n,"keepdims",1),last=ox_int(g,n,"select_last_index",0);
        OX_REQUIRE(g,(keep==0 || keep==1) && (last==0 || last==1),"ONNX ArgMax flags");
        n->param_size=16u;
        ox_put32(p+4u,(uint32_t)ox_int(g,n,"axis",0));
        ox_put32(p+8u,(uint32_t)keep);
        ox_put32(p+12u,(uint32_t)last);
    } else if(op==47u) {
        ox_attr* equation=ox_attr_find(n,"equation");
        OX_REQUIRE(g,equation!=NULL && strcmp(equation->string,"bmd,bnd->bmn")==0,
                   "ONNX Einsum equation unsupported");
    } else if(op==34u && in[0]->metadata && ox_int(g,n,"to",0)==1) {
        uint32_t j;
        n->opcode=46u;
        n->param_size=112u;
        n->lowered_count=0u;
        n->resize_reference=OX_NONE;
        ox_put16(p+2u,(uint16_t)in[0]->shape.rank);
        ox_put32(p+4u,in[0]->control_count);
        for(j=0u;j<in[0]->shape.rank;++j)
            ox_put32(p+8u+j*4u,(uint32_t)in[0]->shape.dimensions[j]);
        for(j=0u;j<in[0]->control_count;++j) {
            uint8_t axis=in[0]->control_input_axes[j];
            if(axis!=0u) {
                uint32_t reference=in[0]->control_tensor[j];
                OX_REQUIRE(g,n->resize_reference==OX_NONE || n->resize_reference==reference,
                           "ONNX shape Cast requires one shape reference");
                n->resize_reference=reference; n->lowered_count=1u;
            }
            ox_put64(p+40u+j*8u,(uint64_t)in[0]->controls[j]);
            p[104u+j]=axis;
        }
    } else if(op==41u) {
        int64_t batch=ox_int(g,n,"batch_dims",0);
        OX_REQUIRE(g,batch>=0 && batch<8,"ONNX GatherND batch_dims out of bounds");
        n->param_size=8u;
        ox_put32(p+4u,(uint32_t)batch);
    } else if(op==40u) {
        uint32_t j,rank=in[0]->shape.rank;
        OX_REQUIRE(g,in[1]->metadata && in[1]->shape.dtype==LW_DTYPE_I64 &&
                   in[1]->shape.rank==1u && in[1]->control_count==rank,
                   "ONNX Tile requires a repeat vector matching input rank");
        n->param_size=40u; n->lowered_count=1u; n->resize_reference=OX_NONE;
        ox_put16(p+2u,(uint16_t)rank);
        for(j=0u;j<rank;++j) {
            int64_t repeat=in[1]->controls[j];
            uint32_t axis=in[1]->control_input_axes[j];
            if(axis!=0u) {
                uint32_t reference=in[1]->control_tensor[j];
                OX_REQUIRE(g,n->resize_reference==OX_NONE || n->resize_reference==reference,
                           "ONNX Tile requires one shape reference");
                n->resize_reference=reference; n->lowered_count=2u; repeat=-(int64_t)axis;
            } else OX_REQUIRE(g,repeat>0 && repeat<=INT32_MAX,"ONNX Tile repeat out of bounds");
            ox_put32(p+4u+j*4u,(uint32_t)(int32_t)repeat);
        }
    } else if(op==39u) {
        uint32_t j,axis;
        for(j=0u;j<3u;++j)
            OX_REQUIRE(g,in[j]->metadata && in[j]->shape.dtype==LW_DTYPE_I64 &&
                       in[j]->shape.rank==0u && in[j]->control_count==1u &&
                       in[j]->controls[0]>=INT32_MIN && in[j]->controls[0]<=INT32_MAX &&
                       (j==1u || in[j]->control_input_axes[0]==0u),
                       "ONNX Range requires bounded int64 scalars");
        axis=in[1]->control_input_axes[0];
        n->lowered_count=axis==0u?0u:1u;
        n->resize_reference=in[1]->control_tensor[0];
        n->param_size=16u;
        ox_put16(p+2u,(uint16_t)axis);
        ox_put32(p+4u,(uint32_t)in[0]->controls[0]);
        ox_put32(p+8u,(uint32_t)in[2]->controls[0]);
        ox_put32(p+12u,(uint32_t)in[1]->controls[0]);
    } else if(op==34u) {
        int64_t to=ox_int(g,n,"to",0);
        OX_REQUIRE(g,to==1 || to==6 || to==7 || to==9 ||
                   (to==OX_CONTROL_F64 && in[0]->metadata),"ONNX Cast target unsupported");
        ox_put32(p+4u,(uint32_t)to); n->param_size=8u;
    } else if(op==1u || op==18u || op==10u || op==19u) {
        ox_attr* pad=ox_attr_find(n,"auto_pad"); uint32_t j;
        n->param_size=64u;
        OX_REQUIRE(g,ox_attr_find(n,"kernel_shape")!=NULL,"ONNX kernel_shape required");
        ox_list(g,n,"kernel_shape",p+8u,2u,0); ox_list(g,n,"strides",p+16u,2u,1);
        if(op==1u || op==18u) {
            ox_put16(p+2u,2u); ox_put32(p+4u,(uint32_t)ox_int(g,n,"group",1));
            ox_list(g,n,"dilations",p+24u,2u,1); ox_list(g,n,"pads",p+32u,4u,0);
            if(op==18u) {
                ox_attr* a=ox_attr_find(n,"output_padding");
                OX_REQUIRE(g,ox_attr_find(n,"output_shape")==NULL,"ONNX ConvTranspose output_shape unsupported");
                OX_REQUIRE(g,a==NULL || (a->count==2u && a->ints[0]==0 && a->ints[1]==0),
                           "ONNX ConvTranspose output_padding unsupported");
            }
        } else {
            ox_attr* a=ox_attr_find(n,"dilations");
            ox_put32(p+4u,2u); ox_list(g,n,"pads",p+24u,4u,0);
            ox_put32(p+40u,(uint32_t)ox_int(g,n,"ceil_mode",0));
            ox_put32(p+44u,(uint32_t)ox_int(g,n,"count_include_pad",0));
            OX_REQUIRE(g,a==NULL || (a->count==2u && a->ints[0]==1 && a->ints[1]==1),
                       "ONNX pool dilation unsupported");
        }
        if(pad!=NULL && strcmp(pad->string,"NOTSET")!=0) {
            OX_REQUIRE(g,pad->type==3u && strcmp(pad->string,"SAME_UPPER")==0 &&
                           lwm_read_i32(p+16u)==1 && lwm_read_i32(p+20u)==1 &&
                           op!=18u,"ONNX dynamic auto_pad unsupported");
            for(j=0u;j<2u;++j) {
                int64_t total=(int64_t)(lwm_read_i32(p+8u+j*4u)-1)*
                    (op==1u?lwm_read_i32(p+24u+j*4u):1);
                uint32_t off=op==1u?32u:24u;
                OX_REQUIRE(g,total>=0 && total<=INT32_MAX,"ONNX padding overflow");
                ox_put32(p+off+j*4u,(uint32_t)(total/2));
                ox_put32(p+off+8u+j*4u,(uint32_t)(total-total/2));
            }
        }
    } else if(op==6u) {
        n->param_size=16u; ox_float(p+4u,ox_fattr(g,n,"alpha",0.2f)); ox_float(p+8u,ox_fattr(g,n,"beta",0.5f));
    } else if(op==7u) {
        n->param_size=24u; ox_float(p+4u,ox_fattr(g,n,"epsilon",1e-5f)); ox_float(p+8u,ox_fattr(g,n,"momentum",0.9f));
        ox_put32(p+12u,(uint32_t)ox_int(g,n,"training_mode",0));
    } else if(op==8u || (op>=36u && op<=38u)) {
        n->param_size=48u;
        if(strcmp(n->op,"GlobalAveragePool")==0) {
            ox_put16(p+2u,2u); ox_put32(p+4u,1u); ox_put32(p+12u,2u); ox_put32(p+16u,3u);
        } else {
            if(n->count==2u) {
                uint32_t j;
                OX_REQUIRE(g,ox_attr_find(n,"axes")==NULL && in[1]->metadata &&
                    in[1]->shape.dtype==LW_DTYPE_I64 && in[1]->shape.rank==1u &&
                    in[1]->control_count<=8u,"ONNX reduction requires constant axes");
                ox_put16(p+2u,(uint16_t)in[1]->control_count);
                for(j=0u;j<in[1]->control_count;++j) {
                    int64_t axis=in[1]->controls[j];
                    OX_REQUIRE(g,axis>=-8 && axis<8 && in[1]->control_input_axes[j]==0u,
                               "ONNX reduction axis invalid");
                    ox_put32(p+12u+j*4u,(uint32_t)(int32_t)axis);
                }
                n->lowered_count=1u;
            } else ox_axes(g,n,"axes",12u);
            ox_put32(p+4u,(uint32_t)ox_int(g,n,"keepdims",1));
            ox_put32(p+8u,(uint32_t)ox_int(g,n,"noop_with_empty_axes",0));
        }
    } else if(op==11u || op==12u || op==13u) {
        n->param_size=40u;
        if(g->opset>=13u && op!=12u && n->count==2u) {
            uint32_t j;
            OX_REQUIRE(g,ox_attr_find(n,"axes")==NULL &&
                in[1]->metadata && in[1]->shape.dtype==LW_DTYPE_I64 &&
                in[1]->shape.rank==1u && in[1]->control_count!=0u,
                "ONNX Squeeze/Unsqueeze requires constant int64 axes");
            n->lowered_count=1u;
            ox_put16(p+2u,(uint16_t)in[1]->control_count);
            for(j=0u;j<in[1]->control_count;++j) {
                int64_t axis=in[1]->controls[j];
                OX_REQUIRE(g,axis>=-8 && axis<8,"ONNX Squeeze/Unsqueeze axis out of range");
                ox_put32(p+4u+j*4u,(uint32_t)(int32_t)axis);
            }
        } else ox_axes(g,n,op==12u?"perm":"axes",4u);
    } else if(op==15u || op==17u) {
        int32_t default_axis=op==15u && g->opset>=13u?-1:1;
        n->param_size=16u; ox_put32(p+4u,(uint32_t)ox_int(g,n,"axis",default_axis));
    } else if(op==20u) {
        ox_attr* mode=ox_attr_find(n,"mode");
        ox_attr* coord=ox_attr_find(n,"coordinate_transformation_mode");
        ox_attr* nearest=ox_attr_find(n,"nearest_mode"); uint32_t j;
        int half_pixel=mode!=NULL && mode->type==3u && strcmp(mode->string,"linear")==0 &&
            coord!=NULL && coord->type==3u && strcmp(coord->string,"half_pixel")==0;
        if(half_pixel && n->count==3u) {
            OX_REQUIRE(g,in[0]->shape.rank==4u && in[1]->constant && in[1]->bytes==0u &&
                in[2]->constant && in[2]->shape.dtype==LW_DTYPE_F32 && in[2]->bytes==16u &&
                lwm_read_u32(in[2]->raw)==0x3f800000u &&
                lwm_read_u32(in[2]->raw+4u)==0x3f800000u,
                "ONNX half_pixel Resize requires constant spatial scales");
            n->opcode=27u; n->param_size=16u; n->lowered_count=1u;
            for(j=2u;j<4u;++j) {
                uint32_t bits=lwm_read_u32(in[2]->raw+j*4u);
                float scale;
                memcpy(&scale,&bits,sizeof(scale));
                OX_REQUIRE(g,isfinite(scale) && scale>=1.0f && scale<=64.0f &&
                    floorf(scale)==scale,"ONNX half_pixel Resize requires integer upsampling scales");
                ox_put32(p+4u+(j-2u)*4u,(uint32_t)scale);
            }
            ox_put32(p+12u,3u);
            return;
        }
        if(n->count==4u) {
            int linear=mode!=NULL && mode->type==3u && strcmp(mode->string,"linear")==0 &&
                coord!=NULL && coord->type==3u && strcmp(coord->string,"align_corners")==0;
            int nearest_sizes=mode!=NULL && mode->type==3u && strcmp(mode->string,"nearest")==0 &&
                coord!=NULL && coord->type==3u && strcmp(coord->string,"asymmetric")==0 &&
                nearest!=NULL && nearest->type==3u && strcmp(nearest->string,"floor")==0;
            OX_REQUIRE(g,in[0]->shape.rank==4u && in[1]->constant && in[1]->bytes==0u &&
                in[2]->constant && in[2]->bytes==0u && in[3]->metadata &&
                in[3]->shape.dtype==LW_DTYPE_I64 && in[3]->shape.rank==1u &&
                in[3]->control_count==4u && in[3]->controls[0]==in[0]->shape.dimensions[0] &&
                in[3]->controls[1]==in[0]->shape.dimensions[1] &&
                (linear || nearest_sizes || half_pixel),"ONNX Resize sizes require supported spatial interpolation");
            n->opcode=27u; n->param_size=16u; n->lowered_count=1u;
            n->resize_reference=OX_NONE;
            ox_put32(p+12u,half_pixel?2u:(uint32_t)nearest_sizes);
            for(j=2u;j<4u;++j) {
                uint8_t axis=in[3]->control_input_axes[j];
                int64_t size=in[3]->controls[j];
                OX_REQUIRE(g,size>0 && size<=INT32_MAX && (axis==0u || axis==j+1u),
                    "ONNX Resize spatial dimension unsupported");
                if(axis!=0u) {
                    uint32_t reference=in[3]->control_tensor[j];
                    OX_REQUIRE(g,n->resize_reference==OX_NONE || n->resize_reference==reference,
                        "ONNX Resize requires one spatial shape reference");
                    n->resize_reference=reference;
                    n->lowered_count=2u;
                    size=0;
                }
                ox_put32(p+4u+(j-2u)*4u,(uint32_t)size);
            }
            return;
        }
        OX_REQUIRE(g,n->count==3u && in[1]->constant && in[1]->bytes==0u &&
                       in[2]->constant && in[2]->shape.dtype==LW_DTYPE_F32 && in[2]->bytes==16u &&
                       mode!=NULL && strcmp(mode->string,"nearest")==0 &&
                       coord!=NULL && strcmp(coord->string,"asymmetric")==0 &&
                       nearest!=NULL && strcmp(nearest->string,"floor")==0,"ONNX Resize pattern unsupported");
        n->param_size=32u; n->lowered_count=1u; ox_put16(p+2u,4u);
        for(j=0u;j<4u;++j) memcpy(p+4u+j*4u,in[2]->raw+j*4u,4u);
    } else if(op==28u) {
        ox_attr* mode=ox_attr_find(n,"mode");
        uint32_t j, rank=in[0]->shape.rank;
        OX_REQUIRE(g,mode!=NULL && mode->type==3u && strcmp(mode->string,"reflect")==0 &&
            rank!=0u && in[1]->constant && in[1]->shape.dtype==LW_DTYPE_I64 &&
            in[1]->shape.rank==1u && in[1]->bytes==(size_t)rank*16u &&
            (n->count==2u || (in[2]->constant && in[2]->shape.dtype==LW_DTYPE_F32 &&
                in[2]->shape.rank==0u && in[2]->bytes==4u)),
            "ONNX Pad requires reflect mode and constant pads");
        n->param_size=72u; n->lowered_count=1u; ox_put16(p+2u,(uint16_t)rank);
        for(j=0u;j<rank*2u;++j) {
            uint64_t pad=lwm_read_u64(in[1]->raw+j*8u);
            OX_REQUIRE(g,pad<=INT32_MAX,"ONNX Pad requires nonnegative bounded pads");
            ox_put32(p+8u+j*4u,(uint32_t)pad);
        }
    } else if(op==26u) {
        ox_attr* mode=ox_attr_find(n,"mode");
        ox_attr* padding=ox_attr_find(n,"padding_mode");
        int64_t aligned=ox_int(g,n,"align_corners",0);
        OX_REQUIRE(g,g->opset>=16u &&
            (mode==NULL || (mode->type==3u && strcmp(mode->string,"bilinear")==0)) &&
            (padding==NULL || (padding->type==3u && strcmp(padding->string,"zeros")==0)) &&
            (aligned==0 || aligned==1),"ONNX GridSample requires bilinear zero padding");
        n->param_size=8u; ox_put32(p+4u,(uint32_t)aligned);
    } else if(op==33u) {
        uint32_t j, rank=in[1]->control_count;
        OX_REQUIRE(g,in[1]->metadata && in[1]->shape.dtype==LW_DTYPE_I64 &&
            in[1]->shape.rank==1u && rank>0u && rank<=8u,"ONNX Expand requires a bounded shape vector");
        n->param_size=40u; n->lowered_count=1u; n->resize_reference=OX_NONE;
        ox_put16(p+2u,(uint16_t)rank);
        for(j=0u;j<rank;++j) {
            uint8_t axis=in[1]->control_input_axes[j];
            int64_t size=in[1]->controls[j];
            OX_REQUIRE(g,size>0 && size<=INT32_MAX,"ONNX Expand extent invalid");
            if(axis!=0u) {
                uint32_t reference=in[1]->control_tensor[j];
                OX_REQUIRE(g,axis==j+1u && g->values[reference].shape.rank==rank &&
                    (n->resize_reference==OX_NONE || n->resize_reference==reference),
                    "ONNX Expand requires a matching shape reference");
                n->resize_reference=reference;
                n->lowered_count=2u;
                size=0;
            }
            ox_put32(p+4u+j*4u,(uint32_t)size);
        }
    } else if(op==32u) {
        int64_t axis=ox_int(g,n,"axis",-1);
        float epsilon=ox_fattr(g,n,"epsilon",1e-5f);
        OX_REQUIRE(g,g->opset>=17u && axis>=-8 && axis<8 && isfinite(epsilon) &&
            epsilon>=0.0f && ox_int(g,n,"stash_type",1)==1,"ONNX LayerNormalization parameters unsupported");
        n->param_size=16u;
        ox_put32(p+4u,(uint32_t)(int32_t)axis);
        ox_float(p+8u,epsilon);
    } else if(op==31u) {
        int64_t axis=ox_int(g,n,"axis",-1), largest=ox_int(g,n,"largest",1);
        OX_REQUIRE(g,in[1]->metadata && in[1]->shape.dtype==LW_DTYPE_I64 &&
            in[1]->shape.rank==1u && in[1]->control_count==1u &&
            in[1]->controls[0]>0 && in[1]->controls[0]<=INT32_MAX &&
            axis>=-8 && axis<8 && (largest==0 || largest==1) &&
            ox_int(g,n,"sorted",1)==1,"ONNX TopK requires bounded K and sorted output");
        n->param_size=16u; n->lowered_count=1u;
        ox_put32(p+4u,(uint32_t)(int32_t)axis);
        ox_put32(p+8u,(uint32_t)in[1]->controls[0]);
        ox_put32(p+12u,(uint32_t)largest);
    } else if(n->split_count!=0u) {
        int64_t axis=ox_int(g,n,"axis",0), start=0, end=0, total=0;
        uint32_t i;
        OX_REQUIRE(g,in[1]->metadata && in[1]->shape.dtype==LW_DTYPE_I64 &&
            in[1]->shape.rank==1u && in[1]->control_count==n->split_count,
            "ONNX Split needs constant int64 extents");
        if(axis<0) axis+=in[0]->shape.rank;
        OX_REQUIRE(g,axis>=0 && axis<in[0]->shape.rank,"ONNX Split axis invalid");
        for(i=0u;i<n->split_count;++i) {
            int64_t size=in[1]->controls[i];
            OX_REQUIRE(g,size>0 && size<=INT32_MAX-total,"ONNX Split extent invalid");
            if(i==n->split_index) { start=total; end=total+size; }
            total+=size;
        }
        OX_REQUIRE(g,total==in[0]->shape.dimensions[axis],"ONNX Split extent sum mismatch");
        n->opcode=25u; n->param_size=136u; n->lowered_count=1u;
        ox_put16(p+2u,1u);
        ox_put32(p+4u,(uint32_t)start); ox_put32(p+36u,(uint32_t)end);
        ox_put32(p+68u,(uint32_t)axis); ox_put32(p+100u,1u);
    } else if(op==25u) ox_slice_params(g,n,in);
    else if(op==16u) n->lowered_count=1u;
    else if(op==30u) OX_REQUIRE(g,g->opset>=14u,"ONNX HardSwish requires opset 14 or later");
}
static void ox_numeric_shape(ox_graph* g,ox_node* n,ox_value** in,ox_value* out) {
    uint8_t storage[144]={0},node[72]={0};
    lw_runtime_tensor tensors[10]; lw_model model; lw_session session;
    uint32_t rank=in[0]->shape.rank,i;
    memset(&model,0,sizeof(model)); memset(&session,0,sizeof(session)); memset(tensors,0,sizeof(tensors));
    for(i=0u;i<n->lowered_count;++i) tensors[i]=in[i]->shape;
    if((n->opcode==27u || n->opcode==33u || n->opcode==40u) && n->lowered_count==2u)
        tensors[1]=g->values[n->resize_reference].shape;
    if(n->opcode==2u || n->opcode==3u || n->opcode==4u || n->opcode==14u || n->opcode==22u || n->opcode==24u)
        rank=rank>in[1]->shape.rank?rank:in[1]->shape.rank;
    if(n->opcode==47u) rank=3u;
    if((n->opcode==42u || n->opcode==49u || n->opcode==LW_OP_LESS || n->opcode==LW_OP_F32_MOD) &&
       rank<in[1]->shape.rank) rank=in[1]->shape.rank;
    if(n->opcode==LW_OP_ARGMAX && lwm_read_u32(n->params+8u)==0u && rank!=0u) --rank;
    if(n->opcode==41u) {
        uint32_t index_rank=in[1]->shape.rank,batch=lwm_read_u32(n->params+4u),tuple;
        OX_REQUIRE(g,index_rank>batch && rank>batch,"ONNX GatherND rank is invalid");
        tuple=(uint32_t)in[1]->shape.dimensions[index_rank-1u];
        OX_REQUIRE(g,tuple>0u && tuple<=rank-batch,"ONNX GatherND tuple width is invalid");
        rank=index_rank-1u+rank-batch-tuple;
    }
    if(n->opcode==46u && n->lowered_count!=0u) tensors[0]=g->values[n->resize_reference].shape;
    if(n->opcode==39u) {
        rank=1u;
        if(n->lowered_count!=0u) tensors[0]=g->values[n->resize_reference].shape;
    }
    if(n->opcode==35u) {
        if(rank<in[1]->shape.rank) rank=in[1]->shape.rank;
        if(rank<in[2]->shape.rank) rank=in[2]->shape.rank;
    }
    if(n->opcode==33u && rank<lwm_read_u16(n->params+2u)) rank=lwm_read_u16(n->params+2u);
    if(n->opcode==11u) {
        uint32_t axes=lwm_read_u16(n->params+2u);
        if(axes!=0u) { OX_REQUIRE(g,axes<=rank,"ONNX Squeeze rank"); rank-=axes; }
        else { rank=0u; for(i=0u;i<in[0]->shape.rank;++i) if(in[0]->shape.dimensions[i]!=1) ++rank; }
    } else if(n->opcode==13u) rank+=lwm_read_u16(n->params+2u);
    else if((n->opcode==8u || (n->opcode>=36u && n->opcode<=38u)) &&
            lwm_read_u32(n->params+4u)==0u &&
            (lwm_read_u16(n->params+2u)!=0u || lwm_read_u32(n->params+8u)==0u)) {
        uint32_t axes=lwm_read_u16(n->params+2u);
        OX_REQUIRE(g,axes<=rank,"ONNX ReduceMean rank"); rank=axes==0u?0u:rank-axes;
    } else if(n->opcode==16u) {
        uint64_t elements=1u,known=1u; int32_t missing=-1;
        OX_REQUIRE(g,n->count==2u && in[1]->metadata &&
                   in[1]->shape.dtype==LW_DTYPE_I64 && in[1]->shape.rank==1u,
                   "ONNX Reshape requires an int64 shape vector");
        rank=in[1]->control_count;
        for(i=0u;i<in[0]->shape.rank;++i) {
            OX_REQUIRE(g,elements<=UINT64_MAX/(uint32_t)in[0]->shape.dimensions[i],"ONNX Reshape overflow");
            elements*=(uint32_t)in[0]->shape.dimensions[i];
        }
        for(i=0u;i<rank;++i) {
            int64_t d=in[1]->controls[i];
            if(d==0) { OX_REQUIRE(g,i<in[0]->shape.rank,"ONNX Reshape copy axis"); d=in[0]->shape.dimensions[i]; }
            OX_REQUIRE(g,d>=-1 && d!=0 && d<=INT32_MAX,"ONNX Reshape dimension");
            tensors[8].dimensions[i]=(int32_t)d;
            if(d==-1) { OX_REQUIRE(g,missing==-1,"ONNX Reshape multiple -1"); missing=(int32_t)i; }
            else { OX_REQUIRE(g,known<=UINT64_MAX/(uint32_t)d,"ONNX Reshape overflow"); known*=(uint32_t)d; }
        }
        if(missing>=0) {
            OX_REQUIRE(g,elements%known==0u && elements/known<=INT32_MAX,"ONNX Reshape mismatch");
            tensors[8].dimensions[missing]=(int32_t)(elements/known);
        } else OX_REQUIRE(g,elements==known,"ONNX Reshape mismatch");
    }
    OX_REQUIRE(g,rank<=8u,"ONNX resolved rank budget");
    tensors[8].dtype=n->opcode==34u?ox_dtype(g,lwm_read_u32(n->params+4u)):
        n->opcode==46u?LW_DTYPE_F32:(n->opcode==39u || n->opcode==LW_OP_ARGMAX)?LW_DTYPE_I64:
        (n->opcode==42u || n->opcode==LW_OP_LESS)?LW_DTYPE_U8:n->opcode==35u?in[1]->shape.dtype:in[0]->shape.dtype;
    tensors[8].rank=rank;
    if(n->opcode!=16u) for(i=0u;i<rank;++i) tensors[8].dimensions[i]=-1;
    if(n->opcode==31u) {
        tensors[9]=tensors[8];
        tensors[9].dtype=LW_DTYPE_I64;
    }
    model.bytes=storage; session.model=&model; session.tensors=tensors;
    ox_put16(node,n->opcode); ox_put16(node+2u,(uint16_t)n->lowered_count);
    ox_put16(node+4u,n->opcode==31u?2u:1u);
    for(i=0u;i<n->lowered_count;++i) ox_put32(node+8u+i*4u,i);
    ox_put32(node+40u,8u);
    if(n->opcode==31u) ox_put32(node+44u,9u);
    if(n->param_size!=0u) { memcpy(storage+8u,n->params,n->param_size); ox_put64(node+56u,8u); }
    g->status=lw_resolve_import_node(&session,node,OX_MAX_BYTES,g->error);
    if(g->status!=LW_STATUS_OK) {
        lw_error local;
        if(g->error==NULL) longjmp(*g->escape,1);
        local=*g->error;
        ox_bad(g,g->status,local.message);
    }
    out->shape=tensors[8]; out->ready=1u; out->metadata=0u;
    if(n->opcode==31u) {
        ox_value* indices=&g->values[n->indices_output];
        indices->shape=tensors[9]; indices->ready=1u; indices->metadata=0u;
    }
}
static void ox_metadata(ox_graph* g,ox_node* n,ox_value** in,ox_value* out,int fixed_graph) {
    uint32_t i,j,count=0u; out->metadata=1u; out->ready=1u;
    memset(out->control_input_axes,0,sizeof(out->control_input_axes));
    if(strcmp(n->op,"Shape")==0) {
        out->control_count=in[0]->shape.rank;
        for(i=0u;i<out->control_count;++i) {
            out->controls[i]=in[0]->shape.dimensions[i];
            if(!fixed_graph && !in[0]->constant && !in[0]->metadata) {
                out->control_input_axes[i]=(uint8_t)(i+1u);
                out->control_tensor[i]=(uint32_t)(in[0]-g->values);
            }
        }
        out->shape.dtype=LW_DTYPE_I64; out->shape.rank=1u;
        out->shape.dimensions[0]=(int32_t)out->control_count;
    } else if(strcmp(n->op,"Concat")==0) {
        OX_REQUIRE(g,ox_int(g,n,"axis",0)==0,"ONNX metadata Concat axis");
        for(i=0u;i<n->count;++i) {
            OX_REQUIRE(g,in[i]->metadata && in[i]->control_count<=8u-count,"ONNX metadata Concat budget");
            for(j=0u;j<in[i]->control_count;++j) {
                out->controls[count]=in[i]->controls[j];
                out->control_tensor[count]=in[i]->control_tensor[j];
                out->control_input_axes[count++]=in[i]->control_input_axes[j];
            }
        }
        out->control_count=count;
    } else if(strcmp(n->op,"Slice")==0) {
        int64_t start,end,step; int32_t len=(int32_t)in[0]->control_count;
        OX_REQUIRE(g,lwm_read_u16(n->params+2u)==1u && lwm_read_i32(n->params+68u)==0,"ONNX metadata Slice axes");
        start=lwm_read_i32(n->params+4u); end=lwm_read_i32(n->params+36u); step=lwm_read_i32(n->params+100u);
        OX_REQUIRE(g,step>0,"ONNX metadata Slice step");
        if(start<0) start+=len;
        if(end<0) end+=len;
        if(start<0) start=0;
        if(start>len) start=len;
        if(end<0) end=0;
        if(end>len) end=len;
        for(;start<end;start+=step) {
            out->controls[count]=in[0]->controls[start];
            out->control_tensor[count]=in[0]->control_tensor[start];
            out->control_input_axes[count++]=in[0]->control_input_axes[start];
        }
        out->control_count=count;
        out->shape=in[0]->shape;
        OX_REQUIRE(g,out->shape.rank==1u,"ONNX metadata Slice requires a vector");
        out->shape.dimensions[0]=(int32_t)count;
        return;
    } else if(n->opcode==34u && (lwm_read_u32(n->params+4u)==6u || lwm_read_u32(n->params+4u)==7u ||
                                lwm_read_u32(n->params+4u)==OX_CONTROL_F64)) {
        uint32_t target=lwm_read_u32(n->params+4u);
        out->control_count=in[0]->control_count;
        for(i=0u;i<out->control_count;++i) {
            OX_REQUIRE(g,target!=6u ||
                       (in[0]->controls[i]>=INT32_MIN && in[0]->controls[i]<=INT32_MAX),
                       "ONNX shape Cast exceeds INT32 bounds");
            OX_REQUIRE(g,target!=OX_CONTROL_F64 ||
                       ((fixed_graph || in[0]->control_input_axes[i]==0u) &&
                        in[0]->controls[i]>=-INT64_C(9007199254740992) &&
                        in[0]->controls[i]<=INT64_C(9007199254740992)),
                       "ONNX shape Cast requires an exact double control");
            out->controls[i]=in[0]->controls[i];
            out->control_input_axes[i]=in[0]->control_input_axes[i];
            out->control_tensor[i]=in[0]->control_tensor[i];
        }
        if(target==OX_CONTROL_F64 || in[0]->shape.dtype==OX_CONTROL_F64) {
            out->shape=in[0]->shape;
            out->shape.dtype=target==OX_CONTROL_F64?OX_CONTROL_F64:ox_dtype(g,target);
            return;
        }
    } else if(n->opcode==22u && fixed_graph) {
        uint32_t a=in[0]->control_count,b=in[1]->control_count;
        OX_REQUIRE(g,in[1]->metadata && in[0]->shape.dtype==LW_DTYPE_I64 &&
                   in[1]->shape.dtype==LW_DTYPE_I64 && (a==b || a==1u || b==1u),
                   "ONNX shape Sub requires broadcastable int64 controls");
        ox_numeric_shape(g,n,in,out);
        OX_REQUIRE(g,out->shape.rank<=1u && a!=0u && b!=0u,"ONNX shape Sub requires scalars or vectors");
        out->metadata=1u; out->control_count=a>b?a:b;
        for(i=0u;i<out->control_count;++i) {
            int64_t x=in[0]->controls[a==1u?0u:i],y=in[1]->controls[b==1u?0u:i];
            OX_REQUIRE(g,(y<=0 || x>=INT64_MIN+y) && (y>=0 || x<=INT64_MAX+y),
                       "ONNX shape Sub overflow");
            out->controls[i]=x-y;
        }
        return;
    } else if(strcmp(n->op,"Squeeze")==0 || strcmp(n->op,"Unsqueeze")==0 ||
              strcmp(n->op,"Reshape")==0) {
        out->control_count=in[0]->control_count; memcpy(out->controls,in[0]->controls,sizeof(out->controls));
        memcpy(out->control_input_axes,in[0]->control_input_axes,sizeof(out->control_input_axes));
        memcpy(out->control_tensor,in[0]->control_tensor,sizeof(out->control_tensor));
    } else ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX unsupported shape operator");
    if(strcmp(n->op,"Shape")!=0) {
        ox_numeric_shape(g,n,in,out);
        out->metadata=1u;
    }
}
static void ox_check_attributes(ox_graph* g,ox_node* n) {
    const char* allowed=",";
    uint32_t i;
    switch(n->opcode) {
    case 1u: allowed=",auto_pad,kernel_shape,strides,dilations,pads,group,"; break;
    case 18u: allowed=",auto_pad,kernel_shape,strides,dilations,pads,group,output_padding,output_shape,"; break;
    case 6u: allowed=",alpha,beta,"; break;
    case 7u: allowed=",epsilon,momentum,training_mode,spatial,"; break;
    case 36u: case 37u: case 38u:
    case 8u: allowed=strcmp(n->op,"GlobalAveragePool")==0?",":",axes,keepdims,noop_with_empty_axes,"; break;
    case 10u: case 19u: allowed=",auto_pad,kernel_shape,strides,pads,dilations,ceil_mode,count_include_pad,storage_order,"; break;
    case 11u: case 13u: allowed=",axes,"; break;
    case 12u: allowed=",perm,"; break;
    case 16u: allowed=",allowzero,"; break;
    case 15u: case 17u: allowed=",axis,"; break;
    case 20u: allowed=",mode,coordinate_transformation_mode,nearest_mode,"; break;
    case 25u: allowed=",starts,ends,axes,steps,"; break;
    case 28u: allowed=",mode,"; break;
    case 26u: allowed=",mode,padding_mode,align_corners,"; break;
    case 31u: allowed=",axis,largest,sorted,"; break;
    case 50u: allowed=",reduction,"; break;
    case LW_OP_ARGMAX: allowed=",axis,keepdims,select_last_index,"; break;
    case 49u: allowed=",fmod,"; break;
    case 47u: allowed=",equation,"; break;
    case 41u: allowed=",batch_dims,"; break;
    case 34u: allowed=",to,"; break;
    case 32u: allowed=",axis,epsilon,stash_type,"; break;
    default: break;
    }
    if(n->split_count!=0u) allowed=",axis,";
    for(i=0u;i<n->attr_count;++i) {
        char key[68]; (void)snprintf(key,sizeof(key),",%s,",n->attrs[i].name);
        if(strstr(allowed,key)==NULL) {
            char message[144];
            (void)snprintf(message,sizeof(message),"ONNX %s attribute %s unsupported",
                           n->op,n->attrs[i].name);
            ox_bad(g,LW_STATUS_UNSUPPORTED,message);
        }
    }
    if(n->opcode==16u) OX_REQUIRE(g,ox_int(g,n,"allowzero",0)==0,"ONNX Reshape allowzero unsupported");
    if(n->opcode==7u) OX_REQUIRE(g,ox_int(g,n,"spatial",1)==1,"ONNX nonspatial BN unsupported");
    if(n->opcode==19u) OX_REQUIRE(g,ox_int(g,n,"storage_order",0)==0,"ONNX pool storage order unsupported");
}
static void ox_arity(ox_graph* g,ox_node* n) {
    uint32_t lo=1u,hi=1u;
    if(n->opcode==1u || n->opcode==18u || n->opcode==32u) { lo=2u; hi=3u; }
    else if(n->opcode==2u || n->opcode==3u || n->opcode==4u || n->opcode==14u ||
            n->opcode==16u || n->opcode==22u || n->opcode==24u || n->opcode==26u ||
            n->opcode==29u || n->opcode==31u || n->opcode==33u || n->opcode==40u || n->opcode==41u || n->opcode==42u || n->opcode==47u ||
            n->opcode==48u || n->opcode==49u || n->opcode==LW_OP_LESS) lo=hi=2u;
    else if(n->opcode==35u || n->opcode==39u || n->opcode==45u || n->opcode==50u) lo=hi=3u;
    else if((n->opcode==38u && g->opset>=13u) ||
            ((n->opcode==36u || n->opcode==37u || n->opcode==8u) && g->opset>=18u &&
             strcmp(n->op,"GlobalAveragePool")!=0)) hi=2u;
    else if(n->opcode==7u) lo=hi=5u;
    else if(n->opcode==20u) { lo=3u; hi=4u; }
    else if(n->opcode==28u) { lo=2u; hi=3u; }
    else if(n->opcode==17u) hi=8u;
    else if(n->opcode==25u) hi=5u;
    else if(n->split_count!=0u) lo=hi=2u;
    else if(g->opset>=13u && (n->opcode==11u || n->opcode==13u)) hi=2u;
    if(n->count<lo || n->count>hi) {
        char message[112];
        (void)snprintf(message,sizeof(message),"ONNX %s input count %u unsupported",
                       n->op,(unsigned)n->count);
        ox_bad(g,LW_STATUS_INVALID_FORMAT,message);
    }
}
/* Shape-only passes at two representative sizes discover changing axes for
 * this PP-OCR subset. Runtime session creation resolves the actual size using
 * the same shape rules; this is not a general symbolic ONNX shape engine. */
/* Evaluate scalar shape arithmetic only when its values are proven constant.
 * DocLayout uses FP32 scale/add/cast around dimensions before forming shapes. */
static int ox_fold_shape_scalar(ox_graph* g,ox_node* n,ox_value** in,ox_value* out,int fixed_graph) {
    uint32_t to=0u,width=4u,j;
    const lw_runtime_tensor* shape=&in[0]->shape;
    float value=0.0f;
    int64_t integer=0;
    for(j=0u;j<shape->rank;++j) if(shape->dimensions[j]!=1) return 0;
    if(n->opcode==34u) {
        int64_t target=ox_int(g,n,"to",0);
        if(target==1 && in[0]->metadata && in[0]->control_count==1u &&
           (fixed_graph || in[0]->control_input_axes[0]==0u)) {
            to=1u; value=(float)in[0]->controls[0];
        } else if((target==6 || target==7) && in[0]->shape_folded &&
                  in[0]->shape.dtype==LW_DTYPE_F32) {
            uint32_t bits=lwm_read_u32(in[0]->raw);
            double bound=target==6?2147483648.0:9223372036854775808.0;
            memcpy(&value,&bits,sizeof(value));
            OX_REQUIRE(g,value>=-bound && value<bound,"ONNX shape arithmetic Cast out of range");
            integer=(int64_t)value; to=(uint32_t)target;
        }
    } else if(n->opcode==2u || n->opcode==3u || n->opcode==4u || n->opcode==22u) {
        if((in[0]->shape_folded || in[1]->shape_folded) &&
           in[0]->constant && in[1]->constant && in[1]->bytes==4u &&
           in[0]->shape.dtype==LW_DTYPE_F32 && in[1]->shape.dtype==LW_DTYPE_F32) {
            uint32_t left=lwm_read_u32(in[0]->raw),right=lwm_read_u32(in[1]->raw);
            float x,y;
            memcpy(&x,&left,sizeof(x)); memcpy(&y,&right,sizeof(y));
            value=n->opcode==2u?x+y:n->opcode==3u?x*y:n->opcode==4u?x/y:x-y;
            if(in[1]->shape.rank>shape->rank) shape=&in[1]->shape;
            if(isfinite(value)) to=1u;
        }
    }
    if(to==0u) return 0;
    if(to==7u) width=8u;
    if(out->owned==NULL) {
        OX_REQUIRE(g,width<=OX_MAX_BYTES-g->constant_bytes,"ONNX folded constant budget");
        out->owned=(uint8_t*)malloc(width);
        if(out->owned==NULL) ox_bad(g,LW_STATUS_OUT_OF_MEMORY,"ONNX folded constant allocation");
        g->constant_bytes+=width;
    }
    out->raw=out->owned; out->bytes=width;
    out->shape=*shape; out->shape.dtype=ox_dtype(g,to);
    out->constant=1u; out->ready=1u; out->shape_folded=1u;
    if(to==1u) ox_float(out->owned,value);
    else {
        if(to==7u) ox_put64(out->owned,(uint64_t)integer);
        else ox_put32(out->owned,(uint32_t)integer);
        out->metadata=1u; out->control_count=1u;
        out->controls[0]=integer; out->control_input_axes[0]=0u;
    }
    n->emitted=0u;
    return 1;
}
static void ox_fold_buffer(ox_graph* g,ox_value* out,size_t bytes) {
    if(out->owned==NULL && bytes!=0u) {
        OX_REQUIRE(g,bytes<=OX_MAX_BYTES-g->constant_bytes,"ONNX folded constant budget");
        out->owned=(uint8_t*)calloc(bytes,1u);
        if(out->owned==NULL) ox_bad(g,LW_STATUS_OUT_OF_MEMORY,"ONNX folded constant allocation");
        g->constant_bytes+=bytes;
    } else if(out->owned!=NULL) OX_REQUIRE(g,bytes==out->bytes,"ONNX constant shape varies");
    out->raw=out->owned; out->bytes=bytes;
    out->constant=1u; out->ready=1u;
}

static void ox_materialize_controls(ox_graph* g,ox_value* value,int fixed_graph) {
    uint32_t i,width;
    OX_REQUIRE(g,value->metadata && (value->shape.dtype==LW_DTYPE_I32 || value->shape.dtype==LW_DTYPE_I64),
               "ONNX numeric shape input requires int32 or int64 controls");
    width=value->shape.dtype==LW_DTYPE_I32?4u:8u;
    ox_fold_buffer(g,value,(size_t)value->control_count*width);
    for(i=0u;i<value->control_count;++i) {
        uint8_t* destination=value->owned+i*width;
        OX_REQUIRE(g,fixed_graph || value->control_input_axes[i]==0u,"ONNX numeric shape input must be static");
        if(width==8u) ox_put64(destination,(uint64_t)value->controls[i]);
        else ox_put32(destination,(uint32_t)value->controls[i]);
    }
}

static uint32_t ox_read_float_fill(ox_graph* g,ox_reader r) {
    unsigned f,w;
    uint32_t bits=0u,type=0u,have_value=0u,rank=0u;
    while(ox_tag(g,&r,&f,&w)) {
        if(f==1u && w==2u) {
            ox_reader dims=ox_child(g,&r);
            OX_REQUIRE(g,++rank==1u && ox_var(g,&dims)==1u && dims.p==dims.end,
                       "ONNX ConstantOfShape fill shape");
        } else if(f==1u && w==0u) {
            OX_REQUIRE(g,++rank==1u && ox_var(g,&r)==1u,"ONNX ConstantOfShape fill shape");
        } else if(f==2u && w==0u) {
            OX_REQUIRE(g,type==0u && ox_var(g,&r)==1u,"ONNX ConstantOfShape requires float fill");
            type=1u;
        } else if((f==4u || f==9u) && w==2u) {
            ox_reader data=ox_child(g,&r);
            OX_REQUIRE(g,++have_value==1u && data.end-data.p==4,"ONNX ConstantOfShape fill size");
            bits=lwm_read_u32(data.p);
        } else if(f==4u && w==5u) {
            OX_REQUIRE(g,++have_value==1u,"ONNX ConstantOfShape duplicate fill");
            bits=ox_fixed(g,&r);
        } else if(f==8u && w==2u) ox_skip(g,&r,w);
        else ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX ConstantOfShape fill encoding");
    }
    OX_REQUIRE(g,type==1u && rank==1u && have_value==1u &&
               (bits&UINT32_C(0x7fffffff))<=UINT32_C(0x7f800000),"ONNX ConstantOfShape invalid fill");
    return bits;
}

static int ox_fold_shape_tensor(ox_graph* g,ox_node* n,const ox_value* input,ox_value* out,int fixed_graph) {
    uint32_t axis,rank;
    size_t elements=1u,i;
    if(strcmp(n->op,"EyeLike")==0) {
        uint32_t rows,cols,diagonal;
        OX_REQUIRE(g,(fixed_graph || input->constant) && input->shape.rank==2u &&
                   input->shape.dtype==LW_DTYPE_F32 && n->attr_count==0u,
                   "ONNX EyeLike requires a fixed float matrix and the default diagonal");
        rows=(uint32_t)input->shape.dimensions[0]; cols=(uint32_t)input->shape.dimensions[1];
        OX_REQUIRE(g,rows!=0u && cols!=0u && rows<=OX_MAX_BYTES/4u/cols,"ONNX EyeLike size");
        diagonal=rows<cols?rows:cols;
        out->shape=input->shape;
        ox_fold_buffer(g,out,(size_t)rows*cols*4u);
        for(i=0u;i<diagonal;++i) ox_float(out->owned+(i*cols+i)*4u,1.0f);
    } else if(strcmp(n->op,"ConstantOfShape")==0) {
        const ox_attr* fill=ox_attr_find(n,"value");
        uint32_t bits;
        OX_REQUIRE(g,input->metadata && input->shape.dtype==LW_DTYPE_I64 && input->shape.rank==1u &&
                   n->attr_count==(fill==NULL?0u:1u) && (fill==NULL || fill->type==4u),
                   "ONNX ConstantOfShape requires a shape vector and optional float fill");
        bits=fill==NULL?0u:ox_read_float_fill(g,fill->tensor);
        rank=input->control_count;
        out->shape.dtype=LW_DTYPE_F32; out->shape.rank=rank;
        for(axis=0u;axis<rank;++axis) {
            int64_t dim=input->controls[axis];
            OX_REQUIRE(g,(fixed_graph || input->control_input_axes[axis]==0u) && dim>=0 && dim<=INT32_MAX &&
                       (dim==0 || elements<=OX_MAX_BYTES/4u/(uint32_t)dim),
                       "ONNX ConstantOfShape requires bounded fixed extents");
            elements*=(uint32_t)dim; out->shape.dimensions[axis]=(int32_t)dim;
        }
        ox_fold_buffer(g,out,elements*4u);
        for(i=0u;i<elements;++i) ox_put32(out->owned+i*4u,bits);
    } else if(strcmp(n->op,"NonZero")==0) {
        size_t selected=0u,index=0u;
        OX_REQUIRE(g,input->constant && input->shape.dtype==LW_DTYPE_F32 && input->shape.rank!=0u &&
                   n->attr_count==0u,"ONNX NonZero requires a constant float tensor");
        elements=input->bytes/4u; rank=input->shape.rank;
        for(i=0u;i<elements;++i)
            if((lwm_read_u32(input->raw+i*4u)&UINT32_C(0x7fffffff))!=0u) ++selected;
        OX_REQUIRE(g,selected<=OX_MAX_BYTES/8u/rank,"ONNX NonZero result budget");
        out->shape.dtype=LW_DTYPE_I64; out->shape.rank=2u;
        out->shape.dimensions[0]=(int32_t)rank; out->shape.dimensions[1]=(int32_t)selected;
        ox_fold_buffer(g,out,selected*rank*8u);
        for(i=0u;i<elements;++i) {
            size_t item=i;
            if((lwm_read_u32(input->raw+i*4u)&UINT32_C(0x7fffffff))==0u) continue;
            for(axis=rank;axis!=0u;) {
                size_t dimension=(uint32_t)input->shape.dimensions[--axis];
                ox_put64(out->owned+((size_t)axis*selected+index)*8u,item%dimension);
                item/=dimension;
            }
            ++index;
        }
    } else return 0;
    n->emitted=0u;
    return 1;
}
static void ox_lower(ox_graph* g,unsigned pass) {
    int fixed_graph=1;
    uint32_t i,j;
    for(i=0u;i<g->value_count;++i) {
        ox_value* v=&g->values[i]; v->ready=v->constant;
        if(!v->constant) v->metadata=0u;
    }
    for(i=0u;i<g->input_count;++i) {
        ox_value* input=&g->values[g->inputs[i]];
        for(j=0u;j<input->shape.rank;++j) {
            if(input->dynamic[j]==-1) fixed_graph=0;
            input->shape.dimensions[j]=input->dynamic[j]==-1?(pass==0u?320:640):input->dynamic[j];
        }
        input->ready=1u;
    }
    for(i=0u;i<g->node_count;++i) {
        ox_node* n=&g->nodes[i]; ox_value* in[8]; ox_value* out=&g->values[n->output];
        g->lowering=n;
        if(strcmp(n->op,"Constant")==0) { n->emitted=0u; continue; }
        if(strcmp(n->op,"Identity")==0) {
            uint32_t root;
            OX_REQUIRE(g,n->count==1u && n->inputs[0]!=OX_NONE && n->attr_count==0u,"ONNX Identity arity");
            root=ox_root(g,n->inputs[0]);
            OX_REQUIRE(g,g->values[root].ready,"ONNX graph not topologically ordered");
            out->alias=root; out->ready=1u; n->emitted=0u; continue;
        }
        n->opcode=ox_opcode(n->op); ox_arity(g,n);
        for(j=0u;j<n->count;++j) {
            OX_REQUIRE(g,n->inputs[j]!=OX_NONE,"ONNX omitted input unsupported");
            in[j]=&g->values[ox_root(g,n->inputs[j])];
            OX_REQUIRE(g,in[j]->ready,"ONNX graph not topologically ordered");
        }
        if(n->opcode==0u && n->split_count==0u && ox_fold_shape_tensor(g,n,in[0],out,fixed_graph)) continue;
        ox_check_attributes(g,n);
        if(n->opcode==33u && in[1]->metadata && in[1]->shape.dtype==LW_DTYPE_I64 &&
           in[1]->shape.rank==1u && in[1]->control_count==0u) {
            out->alias=(uint32_t)(in[0]-g->values); out->ready=1u; n->emitted=0u;
            continue;
        }
        if(ox_fold_shape_scalar(g,n,in,out,fixed_graph)) continue;
        if(n->gemm_product)
            OX_REQUIRE(g,in[0]->shape.rank==2u && in[1]->shape.rank==2u,
                       "ONNX Gemm requires matrix inputs");
        if(n->gemm_bias) {
            uint32_t rank=in[1]->shape.rank;
            OX_REQUIRE(g,rank<=2u,"ONNX Gemm bias rank");
            for(j=0u;j<rank;++j)
                OX_REQUIRE(g,in[1]->shape.dimensions[j]==1 ||
                           in[1]->shape.dimensions[j]==in[0]->shape.dimensions[2u-rank+j],
                           "ONNX Gemm bias cannot expand the product");
        }
        if(strcmp(n->op,"Shape")==0) {
            OX_REQUIRE(g,n->count==1u && n->attr_count==0u,"ONNX Shape contract");
            ox_metadata(g,n,in,out,fixed_graph); n->emitted=0u; continue;
        }
        if(n->opcode==0u && n->split_count==0u)
            ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX operator unsupported");
        ox_params(g,n,in);
        if(n->opcode==LW_OP_TILE && in[0]->metadata && !in[0]->constant)
            ox_materialize_controls(g,in[0],fixed_graph);
        if(in[0]->shape_folded && !in[0]->metadata &&
           (n->opcode==11u || n->opcode==13u || n->opcode==16u)) {
            ox_numeric_shape(g,n,in,out);
            out->constant=1u; out->shape_folded=1u;
            out->raw=in[0]->raw; out->bytes=in[0]->bytes; n->emitted=0u;
            continue;
        }
        if(n->opcode==48u) {
            uint32_t count=in[0]->control_count;
            OX_REQUIRE(g,in[0]->metadata && in[1]->metadata &&
                       (in[0]->shape.dtype==LW_DTYPE_I64 || in[0]->shape.dtype==OX_CONTROL_F64) &&
                       in[1]->shape.dtype==in[0]->shape.dtype &&
                       in[0]->shape.rank==1u && in[1]->shape.rank==1u &&
                       count==in[1]->control_count,"ONNX Max requires matching integer shape vectors");
            out->shape=in[0]->shape; out->metadata=1u; out->ready=1u;
            out->control_count=count;
            for(j=0u;j<count;++j) {
                uint8_t a=in[0]->control_input_axes[j],b=in[1]->control_input_axes[j];
                int64_t x=in[0]->controls[j],y=in[1]->controls[j];
                uint32_t selected=x>=y?0u:1u;
                if(!fixed_graph && (a!=0u || b!=0u)) {
                    if(a!=0u && b==0u && y<=1) selected=0u;
                    else if(b!=0u && a==0u && x<=1) selected=1u;
                    else OX_REQUIRE(g,a==b && in[0]->control_tensor[j]==in[1]->control_tensor[j],
                                    "ONNX Max requires a provable shape maximum");
                }
                out->controls[j]=in[selected]->controls[j];
                out->control_input_axes[j]=fixed_graph?0u:in[selected]->control_input_axes[j];
                out->control_tensor[j]=in[selected]->control_tensor[j];
            }
            n->emitted=0u;
            continue;
        }
        if(n->opcode!=39u && n->opcode!=46u && !((n->opcode==40u || n->opcode==41u || n->opcode==50u) && in[0]->constant) && in[0]->metadata) { ox_metadata(g,n,in,out,fixed_graph); n->emitted=0u; continue; }
        for(j=1u;j<n->lowered_count;++j)
            OX_REQUIRE(g,!in[j]->metadata || ((n->opcode==41u || n->opcode==49u || n->opcode==50u) && in[j]->constant) || n->opcode==39u || ((n->opcode==33u || n->opcode==40u) && j==1u),
                       g->values[n->output].name);
        ox_numeric_shape(g,n,in,out); n->emitted=1u;
        if(pass==0u) out->first_rank=out->shape.rank;
        OX_REQUIRE(g,out->first_rank==out->shape.rank,"ONNX varying tensor rank unsupported");
        for(j=0u;j<out->shape.rank;++j) {
            if(pass==0u) out->first[j]=out->shape.dimensions[j];
            out->dynamic[j]=pass==0u?out->first[j]:
                (out->first[j]==out->shape.dimensions[j]?out->first[j]:-1);
        }
        if(n->opcode==31u) {
            ox_value* indices=&g->values[n->indices_output];
            memcpy(indices->dynamic,out->dynamic,sizeof(indices->dynamic));
        }
        if(n->opcode==27u && pass!=0u) {
            for(j=2u;j<4u;++j)
                OX_REQUIRE(g,out->dynamic[j]!=-1 || lwm_read_u32(n->params+12u)==3u ||
                    lwm_read_i32(n->params+4u+(j-2u)*4u)==0,
                    "ONNX Resize requires graph-input provenance for dynamic size");
        }
        if(n->opcode==16u && pass!=0u) {
            uint32_t unresolved=0u;
            for(j=0u;j<out->shape.rank;++j) if(out->dynamic[j]==-1) ++unresolved;
            OX_REQUIRE(g,unresolved<=1u,"ONNX dynamic Reshape multiple varying axes");
        }
    }
    g->lowering=NULL;
}
static size_t ox_align(size_t n) { return (n+7u)&~(size_t)7u; }
static void ox_serialize(ox_graph* g,lw_model* model) {
    uint32_t i,j,tensors=0u,nodes=0u;
    size_t tensor_off,node_off,param_off,param_bytes=0u,weight_off,weight_bytes=0u,size,k;
    uint8_t* b; uint64_t hash=UINT64_C(14695981039346656037);
    for(i=0u;i<g->input_count;++i) g->values[g->inputs[i]].used=1u;
    for(i=0u;i<g->output_count;++i) {
        uint32_t output=ox_root(g,g->outputs[i]);
        ox_value* v=&g->values[output];
        const lw_runtime_tensor* declared=&g->declared_outputs[i];
        OX_REQUIRE(g,v->ready && !v->metadata,"ONNX output not numeric");
        OX_REQUIRE(g,declared->dtype==v->shape.dtype && declared->rank==v->shape.rank,
                   "ONNX output type/rank does not match graph");
        for(j=0u;j<declared->rank;++j)
            OX_REQUIRE(g,declared->dimensions[j]<=0 ||
                         declared->dimensions[j]==v->shape.dimensions[j],
                       "ONNX output dimension does not match graph");
        g->outputs[i]=output;
        v->used=1u;
        v->graph_output=1u;
    }
    for(i=0u;i<g->node_count;++i) if(g->nodes[i].emitted) {
        ox_node* n=&g->nodes[i]; ++nodes; param_bytes+=ox_align(n->param_size);
        g->values[n->output].used=1u;
        if(n->opcode==31u) g->values[n->indices_output].used=1u;
        for(j=0u;j<n->lowered_count;++j) {
            uint32_t ref=((n->opcode==27u || n->opcode==33u || n->opcode==40u) && j==1u) || n->opcode==39u || n->opcode==46u
                ? n->resize_reference : n->inputs[j];
            g->values[ox_root(g,ref)].used=1u;
        }
    }
    for(i=0u;i<g->value_count;++i) if(g->values[i].used) {
        g->values[i].index=tensors++;
        if(g->values[i].constant) weight_bytes+=ox_align(g->values[i].bytes);
    }
    tensor_off=160u+ox_align((size_t)g->input_count*4u)+ox_align((size_t)g->output_count*4u); node_off=tensor_off+(size_t)tensors*80u;
    param_off=node_off+(size_t)nodes*72u; weight_off=param_off+param_bytes; size=weight_off+weight_bytes;
    OX_REQUIRE(g,size<=OX_MAX_BYTES,"ONNX normalized graph budget");
    b=(uint8_t*)calloc(size,1u);
    if(b==NULL) ox_bad(g,LW_STATUS_OUT_OF_MEMORY,"ONNX normalized graph allocation");
    memcpy(b,"LWM0",4u); ox_put16(b+6u,1u); ox_put32(b+8u,160u); ox_put32(b+12u,1u);
    ox_put32(b+16u,tensors); ox_put32(b+20u,nodes); ox_put32(b+24u,g->input_count); ox_put32(b+28u,g->output_count);
    ox_put64(b+32u,160u); ox_put64(b+40u,160u+ox_align((size_t)g->input_count*4u)); ox_put64(b+48u,tensor_off);
    ox_put64(b+56u,node_off); ox_put64(b+64u,param_off); ox_put64(b+72u,param_bytes);
    ox_put64(b+80u,weight_off); ox_put64(b+96u,weight_off); ox_put64(b+104u,weight_bytes);
    ox_put64(b+112u,size);
    for(i=0u;i<g->input_count;++i) ox_put32(b+160u+i*4u,g->values[g->inputs[i]].index);
    for(i=0u;i<g->output_count;++i)
        ox_put32(b+160u+ox_align((size_t)g->input_count*4u)+i*4u,g->values[g->outputs[i]].index);
    weight_bytes=0u;
    for(i=0u;i<g->value_count;++i) if(g->values[i].used) {
        ox_value* v=&g->values[i]; uint8_t* t=b+tensor_off+v->index*80u;
        ox_put32(t,v->shape.dtype); ox_put32(t+4u,v->shape.rank);
        for(j=0u;j<v->shape.rank;++j)
            ox_put32(t+8u+j*4u,(uint32_t)(v->constant?v->shape.dimensions[j]:v->dynamic[j]));
        ox_put32(t+40u,(v->constant?1u:0u)|(v->graph_input?2u:0u)|(v->graph_output?4u:0u)); ox_put64(t+64u,UINT64_MAX);
        if(v->constant && v->bytes!=0u) {
            ox_put64(t+48u,weight_off+weight_bytes); ox_put64(t+56u,v->bytes);
            memcpy(b+weight_off+weight_bytes,v->raw,v->bytes); weight_bytes+=ox_align(v->bytes);
        }
    }
    nodes=0u; param_bytes=0u;
    for(i=0u;i<g->node_count;++i) if(g->nodes[i].emitted) {
        ox_node* n=&g->nodes[i]; uint8_t* p=b+node_off+nodes++*72u;
        ox_put16(p,n->opcode); ox_put16(p+2u,(uint16_t)n->lowered_count);
        ox_put16(p+4u,n->opcode==31u?2u:1u);
        for(j=0u;j<n->lowered_count;++j) {
            uint32_t ref=((n->opcode==27u || n->opcode==33u || n->opcode==40u) && j==1u) || n->opcode==39u || n->opcode==46u
                ? n->resize_reference : n->inputs[j];
            ox_put32(p+8u+j*4u,g->values[ox_root(g,ref)].index);
        }
        ox_put32(p+40u,g->values[n->output].index);
        if(n->opcode==31u) ox_put32(p+44u,g->values[n->indices_output].index);
        if(n->param_size!=0u) {
            ox_put64(p+56u,param_off+param_bytes); ox_put32(p+64u,n->param_size);
            memcpy(b+param_off+param_bytes,n->params,n->param_size); param_bytes+=ox_align(n->param_size);
        }
    }
    for(k=0u;k<size;++k) { hash^=b[k]; hash*=UINT64_C(1099511628211); }
    ox_put64(b+128u,hash); free(model->bytes); model->bytes=b; model->byte_count=size;
}
static lw_status import_onnx(lw_model* model,uint8_t* decoder,uint32_t decoder_size,lw_error* error) {
    ox_graph* g=(ox_graph*)calloc(1u,sizeof(*g)); lw_status status; uint32_t i;
    if(g==NULL) { lw_set_error(error,LW_STATUS_OUT_OF_MEMORY,"ONNX importer allocation"); return LW_STATUS_OUT_OF_MEMORY; }
    g->error=error; g->status=LW_STATUS_INVALID_FORMAT;
    g->escape=(jmp_buf*)malloc(sizeof(*g->escape));
    if(g->escape==NULL) {
        free(g); lw_set_error(error,LW_STATUS_OUT_OF_MEMORY,"ONNX error context allocation");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    if(setjmp(*g->escape)==0) {
        ox_reader r={model->bytes,model->bytes+model->byte_count}; unsigned f,w,graphs=0u;
        OX_REQUIRE(g,model->byte_count<=OX_MAX_BYTES,"ONNX file budget exceeded");
        while(ox_tag(g,&r,&f,&w)) {
            if(f==7u && w==2u) {
                ox_reader graph=ox_child(g,&r),scan=graph;
                unsigned sf,sw; uint32_t constants=0u,nodes=0u;
                OX_REQUIRE(g,++graphs==1u,"ONNX duplicate graph");
                while(ox_tag(g,&scan,&sf,&sw)) {
                    if(sf==1u) ++nodes;
                    if(sf==5u) ++constants;
                    OX_REQUIRE(g,nodes<=OX_MAX_NODES && constants<=OX_MAX_VALUES,"ONNX table budget");
                    ox_skip(g,&scan,sw);
                }
                OX_REQUIRE(g,nodes!=0u,"ONNX empty graph unsupported");
                g->node_capacity=nodes > OX_MAX_NODES/2u ? OX_MAX_NODES : nodes*2u;
                g->value_capacity=nodes*9u+constants+2u;
                if(g->value_capacity>OX_MAX_VALUES) g->value_capacity=OX_MAX_VALUES;
                g->values=(ox_value*)calloc(g->value_capacity,sizeof(*g->values));
                g->nodes=(ox_node*)calloc(g->node_capacity,sizeof(*g->nodes));
                if(g->values==NULL || g->nodes==NULL) ox_bad(g,LW_STATUS_OUT_OF_MEMORY,"ONNX graph tables allocation");
                ox_parse_graph(g,graph,decoder!=NULL);
                if(decoder!=NULL) ox_slanet_weights(g,graph,decoder,decoder_size);
            } else if(f==8u && w==2u) {
                ox_reader c=ox_child(g,&r); unsigned cf,cw; char domain[128]={0}; uint64_t version=0u;
                while(ox_tag(g,&c,&cf,&cw)) {
                    if(cf==1u && cw==2u) ox_string(g,&c,domain,sizeof(domain));
                    else if(cf==2u && cw==0u) version=ox_var(g,&c);
                    else ox_skip(g,&c,cw);
                }
                OX_REQUIRE(g,(domain[0]==0 || strcmp(domain,"ai.onnx")==0) && g->opset==0u &&
                               (version==7u || version==11u || version==13u || version==14u || version==16u || version==17u),
                               "ONNX standard opset 7/11/13/14/16/17 required");
                g->opset=(uint32_t)version;
            } else if(f==25u) ox_bad(g,LW_STATUS_UNSUPPORTED,"ONNX functions unsupported");
            else ox_skip(g,&r,w);
        }
        OX_REQUIRE(g,graphs==1u && g->opset!=0u && g->input_count!=0u && g->output_count!=0u,"ONNX missing graph contract");
        {
            uint32_t slot, image_count=0u;
            for(slot=0u;slot<g->input_count;++slot) {
                ox_value* input=&g->values[g->inputs[slot]];
                memcpy(input->dynamic,input->shape.dimensions,sizeof(input->dynamic));
                input->dynamic[0]=1;
                if(input->shape.rank==4u) ++image_count;
            }
            OX_REQUIRE(g,image_count==1u,"ONNX graph requires one image input");
        }
        ox_lower(g,0u); ox_lower(g,1u); ox_serialize(g,model);
        g->status=lw_validate_lwm_v0(model,error);
    }
    status=g->status;
    if(g->values!=NULL) for(i=0u;i<g->value_count;++i) { free(g->values[i].name); free(g->values[i].owned); }
    free(g->values); free(g->nodes); free(g->escape); free(g); return status;
}

lw_status lw_import_onnx(lw_model* model,lw_error* error) {
    return import_onnx(model,NULL,0u,error);
}

lw_status lw_import_slanet(lw_model* model,uint8_t** decoder,uint64_t* decoder_size,lw_error* error) {
    /* Specialized lowering of the bundled decoder graph. Pin the full graph
     * because changing Loop topology can change semantics with the same weights. */
    const uint32_t bytes=12u+4u*(96u*256u+256u*256u+512u+146u*768u+768u+
        256u*768u+768u+2u*(256u*256u+256u)+256u*50u+50u+256u*8u+8u);
    uint64_t fingerprint=UINT64_C(14695981039346656037);
    size_t i;
    lw_status status;
    if(model->byte_count==7782138u)
        for(i=0u;i<model->byte_count;++i) {
            fingerprint^=model->bytes[i];
            fingerprint*=UINT64_C(1099511628211);
        }
    if(fingerprint!=UINT64_C(0x1dda9c002a2ba3b0)) {
        lw_set_error(error,LW_STATUS_UNSUPPORTED,"SLANet requires the bundled official ONNX export");
        return LW_STATUS_UNSUPPORTED;
    }
    *decoder=(uint8_t*)malloc(bytes);
    if(*decoder==NULL) {
        lw_set_error(error,LW_STATUS_OUT_OF_MEMORY,"unable to allocate SLANet decoder weights");
        return LW_STATUS_OUT_OF_MEMORY;
    }
    status=import_onnx(model,*decoder,bytes,error);
    if(status==LW_STATUS_OK) *decoder_size=bytes;
    else { free(*decoder); *decoder=NULL; }
    return status;
}
