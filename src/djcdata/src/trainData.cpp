#include "../interface/trainData.h"
#include <stdexcept>
#include <utility>


namespace py=pybind11;

namespace djc{

// typeContainer ----------------------------------------------------

typeContainer::typeContainer(const typeContainer& rhs){
    for(const auto& p: rhs.arrays_){
        if(p->dtype() == simpleArrayBase::float32)
            arrays_.emplace_back(new simpleArray_float32(
                    dynamic_cast<const simpleArray_float32&>(*p)));
        else if(p->dtype() == simpleArrayBase::int32)
            arrays_.emplace_back(new simpleArray_int32(
                    dynamic_cast<const simpleArray_int32&>(*p)));
    }
}

typeContainer& typeContainer::operator=(const typeContainer& rhs){
    if(this!=&rhs){
        arrays_.clear();
        for(const auto& p: rhs.arrays_){
            if(p->dtype() == simpleArrayBase::float32)
                arrays_.emplace_back(new simpleArray_float32(
                        dynamic_cast<const simpleArray_float32&>(*p)));
            else if(p->dtype() == simpleArrayBase::int32)
                arrays_.emplace_back(new simpleArray_int32(
                        dynamic_cast<const simpleArray_int32&>(*p)));
        }
    }
    return *this;
}

void typeContainer::push_back(simpleArrayBase& a){
    if(a.dtype() == simpleArrayBase::float32)
        arrays_.emplace_back(new simpleArray_float32(
                dynamic_cast<simpleArray_float32&>(a)));
    else
        arrays_.emplace_back(new simpleArray_int32(
                dynamic_cast<simpleArray_int32&>(a)));
}

void typeContainer::move_back(simpleArrayBase& a){
    if(a.dtype() == simpleArrayBase::float32)
        arrays_.emplace_back(new simpleArray_float32(
                std::move(dynamic_cast<simpleArray_float32&>(a))));
    else
        arrays_.emplace_back(new simpleArray_int32(
                std::move(dynamic_cast<simpleArray_int32&>(a))));
}

bool typeContainer::operator==(const typeContainer& rhs)const{
    if(size() != rhs.size())
        return false;
    for(size_t i=0;i<arrays_.size();i++){
        auto& a = *arrays_.at(i);
        const auto& b = *rhs.arrays_.at(i);
        if(a.dtype() != b.dtype())
            return false;
        if(a.dtype() == simpleArrayBase::float32){
            if(dynamic_cast<const simpleArray_float32&>(a) !=
               dynamic_cast<const simpleArray_float32&>(b))
                return false;
        }
        else if(a.dtype() == simpleArrayBase::int32){
            if(dynamic_cast<const simpleArray_int32&>(a) !=
               dynamic_cast<const simpleArray_int32&>(b))
                return false;
        }
        else
            return false;
    }
    return true;
}

simpleArrayBase& typeContainer::at(size_t idx){
    if(idx>=arrays_.size())
        throw std::out_of_range("typeContainer::at: requested "+std::to_string(idx)+" of "+std::to_string(arrays_.size()));
    return *arrays_.at(idx);
}

const simpleArrayBase& typeContainer::at(size_t idx)const{
    if(idx>=arrays_.size())
        throw std::out_of_range("typeContainer::at: requested "+std::to_string(idx)+" of "+std::to_string(arrays_.size()));
    return *arrays_.at(idx);
}

simpleArray_float32& typeContainer::at_asfloat32(size_t idx){
    if(at(idx).dtype() != simpleArrayBase::float32)
        throw std::runtime_error("typeContainer::at_asfloat32: is not float32");
    return dynamic_cast<simpleArray_float32&>(at(idx));
}

const simpleArray_float32& typeContainer::at_asfloat32(size_t idx)const{
    if(at(idx).dtype() != simpleArrayBase::float32)
        throw std::runtime_error("typeContainer::at_asfloat32: is not float32");
    return dynamic_cast<const simpleArray_float32&>(at(idx));
}

simpleArray_int32& typeContainer::at_asint32(size_t idx){
    if(at(idx).dtype() != simpleArrayBase::int32)
        throw std::runtime_error("typeContainer::at_asfloat32: is not float32");
    return dynamic_cast<simpleArray_int32&>(at(idx));
}

const simpleArray_int32& typeContainer::at_asint32(size_t idx)const{
    if(at(idx).dtype() != simpleArrayBase::int32)
        throw std::runtime_error("typeContainer::at_asfloat32: is not float32");
    return dynamic_cast<const simpleArray_int32&>(at(idx));
}

void typeContainer::clear(){
    arrays_.clear();
}

void typeContainer::writeToFile(FILE *& ofile) const{
    size_t isize=size();
    io::writeToFile(&isize,ofile);
    for(const auto& a : arrays_){
        a->addToFileP(ofile);
    }
}

void typeContainer::readFromFile_priv(FILE *& ifile, bool justmetadata){
    clear();
    size_t isize = 0;
    io::readFromFile(&isize,ifile);
    for(size_t i=0;i<isize;i++){
        simpleArray_float32 tmp; //type doesn't matter, just for util
        auto dtype = tmp.readDtypeTypeFromFileP(ifile);
        if(dtype == simpleArrayBase::float32){
            auto arr = std::make_unique<simpleArray_float32>();
            arr->readFromFileP(ifile,justmetadata);
            arrays_.emplace_back(std::move(arr));
        }
        else if(dtype == simpleArrayBase::int32){
            auto arr = std::make_unique<simpleArray_int32>();
            arr->readFromFileP(ifile,justmetadata);
            arrays_.emplace_back(std::move(arr));
        }
        else
            throw std::runtime_error("typeContainer::readFromFile_priv: unsupported dtype");
    }
}

////////////////// trainData //////////////////////

bool trainData::operator==(const trainData& rhs)const{

    if(feature_arrays_ != rhs.feature_arrays_)
        return false;
    if(truth_arrays_ != rhs.truth_arrays_)
        return false;
    if(weight_arrays_ != rhs.weight_arrays_)
        return false;
    if(feature_shapes_ != rhs.feature_shapes_)
        return false;
    if(truth_shapes_ != rhs.truth_shapes_)
        return false;
    if(weight_shapes_ != rhs. weight_shapes_)
        return false;
    return true;
}


int trainData::storeFeatureArray(simpleArrayBase & a){
    size_t idx = feature_arrays_.size();
    feature_arrays_.move_back(a);
    a.clear();
    updateShapes();
    return idx;
}

int trainData::storeTruthArray(simpleArrayBase& a){
    size_t idx = truth_arrays_.size();
    truth_arrays_.move_back(a);
    a.clear();
    updateShapes();
    return idx;
}

int trainData::storeWeightArray(simpleArrayBase & a){
    size_t idx = weight_arrays_.size();
    weight_arrays_.move_back(a);
    a.clear();
    updateShapes();
    return idx;
}

void trainData::truncate(size_t position){
    *this = split(position);
}


void trainData::append(const trainData& td) {
    //allow empty append
    if (!feature_arrays_.size() && !truth_arrays_.size()
            && !weight_arrays_.size()) {
        *this = td;
        return;
    }
    if(!td.feature_arrays_.size() && !td.truth_arrays_.size()
            && !td.weight_arrays_.size()){
        return ; //nothing to do
    }
    if (feature_arrays_.size() != td.feature_arrays_.size()
            || truth_arrays_.size() != td.truth_arrays_.size()
            || weight_arrays_.size() != td.weight_arrays_.size()) {
        std::cout << "nfeat " << feature_arrays_.size() << "-" << td.feature_arrays_.size() <<'\n'
                << "ntruth " << truth_arrays_.size() << "-" << td.truth_arrays_.size()<<'\n'
                << "nweights " << weight_arrays_.size() << "-" <<  td.weight_arrays_.size() <<std::endl;
        throw std::out_of_range("trainData<T>::append: format not compatible.");
    }
    for(size_t i=0;i<feature_arrays_.size();i++)
        feature_arrays_.at(i).append(td.feature_arrays_.at(i));
    for(size_t i=0;i<truth_arrays_.size();i++)
        truth_arrays_.at(i).append(td.truth_arrays_.at(i));
    for(size_t i=0;i<weight_arrays_.size();i++)
        weight_arrays_.at(i).append(td.weight_arrays_.at(i));
    updateShapes();
}

void trainData::takeFrom(trainData& rhs){
    if(this == &rhs)
        return;
    feature_arrays_ = std::move(rhs.feature_arrays_);
    truth_arrays_ = std::move(rhs.truth_arrays_);
    weight_arrays_ = std::move(rhs.weight_arrays_);
    rhs.clear();
    updateShapes();
}


trainData trainData::split(size_t splitindex) {
    trainData out;

    std::vector<std::pair< typeContainer* , typeContainer*> > vv = {
            {&feature_arrays_, &out.feature_arrays_},
            {&truth_arrays_, &out.truth_arrays_},
            {&weight_arrays_, &out.weight_arrays_}};
    for(auto& a: vv){
        for (size_t i=0;i<a.first->size();i++){
            if(a.first->dtype(i) == simpleArrayBase::float32){
                auto split = a.first->at_asfloat32(i).split(splitindex);
                a.second->push_back(split);
            }
            else if(a.first->dtype(i) == simpleArrayBase::int32){
                auto split = a.first->at_asint32(i).split(splitindex);
                a.second->push_back(split);
            }
            else{
                throw std::runtime_error("trainData::split: do not understand dtype");
            }
        }
    }

    updateShapes();
    out.updateShapes();
    return out;
}

trainData trainData::getSlice(size_t splitindex_begin, size_t splitindex_end)const{
    trainData out;


    std::vector<std::pair<const typeContainer* , typeContainer*> > vv = {
            {&feature_arrays_, &out.feature_arrays_},
            {&truth_arrays_, &out.truth_arrays_},
            {&weight_arrays_, &out.weight_arrays_}};
    for(auto& a: vv){
        for (size_t i=0;i<a.first->size();i++){
            if(a.first->dtype(i) == simpleArrayBase::float32){
                auto split = a.first->at_asfloat32(i).getSlice(splitindex_begin,splitindex_end);
                a.second->push_back(split);
            }
            else if(a.first->dtype(i) == simpleArrayBase::int32){
                auto split = a.first->at_asint32(i).getSlice(splitindex_begin,splitindex_end);
                a.second->push_back(split);
            }
        }
    }

    out.updateShapes();
    return out;
}

trainData trainData::shuffle(const std::vector<size_t>& shuffle_idxs)const{
    trainData out;
    std::vector<std::pair<const typeContainer* , typeContainer*> > vv = {
            {&feature_arrays_, &out.feature_arrays_},
            {&truth_arrays_, &out.truth_arrays_},
            {&weight_arrays_, &out.weight_arrays_}};
    for(auto& a: vv){
        for (size_t i=0;i<a.first->size();i++){
            if(a.first->dtype(i) == simpleArrayBase::float32){
                auto split = a.first->at_asfloat32(i).shuffle(shuffle_idxs);
                a.second->push_back(split);
            }
            else if(a.first->dtype(i) == simpleArrayBase::int32){
                auto split = a.first->at_asint32(i).shuffle(shuffle_idxs);
                a.second->push_back(split);
            }
            else{
                throw std::runtime_error("trainData::shuffle: do not understnad dtype");
            }
        }
    }

    out.updateShapes();
    return out;

}

bool trainData::validSlice(size_t splitindex_begin, size_t splitindex_end)const{

    const std::vector<const typeContainer* > vv = {&feature_arrays_, &truth_arrays_, &weight_arrays_};
    for(const auto& a: vv)
        for (size_t i=0;i<a->size();i++)
            if(! a->at(i).validSlice(splitindex_begin,splitindex_end))
                return false;

    return true;
}

void trainData::writeToFile(std::string filename)const{

    FILE *ofile = fopen(filename.data(), "wb");
    if(!ofile) throw std::runtime_error("trainData::writeToFile: file "+filename+" could not be opened for writing.");
    addToFileP(ofile);
    fclose(ofile);

}

void trainData::addToFile(std::string filename)const{

    FILE *ofile = fopen(filename.data(), "ab");
    if(!ofile) throw std::runtime_error("trainData::addToFile: file "+filename+" could not be opened for writing.");
    addToFileP(ofile);
    fclose(ofile);
}

void trainData::addToFileP(FILE *& ofile)const{
    float version = DJCDATAVERSION;
    io::writeToFile(&version, ofile);

    //shape infos only
    writeNested(getShapes(feature_arrays_), ofile);
    writeNested(getShapes(truth_arrays_), ofile);
    writeNested(getShapes(weight_arrays_), ofile);

    //data
    feature_arrays_.writeToFile(ofile);
    truth_arrays_.writeToFile(ofile);
    weight_arrays_.writeToFile(ofile);
}

void trainData::priv_readFromFile(std::string filename, bool memcp){
    clear();
    FILE *ifile = fopen(filename.data(), "rb");
    char *buf = 0;
    if(false && memcp){
        FILE *diskfile = ifile;
        //check if exists before trying to memcp.
        checkFile(ifile, filename); //not set at start but won't be used

        fseek(diskfile, 0, SEEK_END);
        size_t fsize = ftell(diskfile);
        fseek(diskfile, 0, SEEK_SET);  /* same as rewind(f); */

        buf = new char[fsize];
        int ret = fread(buf, 1, fsize, diskfile);
        if(!ret){
            delete[] buf;
            throw std::runtime_error("trainData<T>::readFromFile: could not read file in memcp mode");
        }
        fclose(diskfile);

        ifile = fmemopen(buf,fsize,"r");
    }

    priv_readSelfFromFileP(ifile,filename);
    //check for eof and add until done. the append step can be heavily optimized! FIXME
    //read one more byte
    int ch = getc(ifile);
    while(! feof(ifile)){
        fseek(ifile,-1,SEEK_CUR);
        append(priv_readFromFileP(ifile,filename));
        ch = getc(ifile);
    }

    fclose(ifile);
    if(buf){
        delete[] buf;
    }
}

trainData trainData::priv_readFromFileP(FILE *& ifile, const std::string& filename)const{
    //include file version check
    trainData out;
    out.checkFile(ifile, filename);
    out.readNested(out.feature_shapes_, ifile);
    out.readNested(out.truth_shapes_, ifile);
    out.readNested(out.weight_shapes_, ifile);

    out.feature_arrays_ .readFromFile(ifile);
    out.truth_arrays_.readFromFile(ifile);
    out.weight_arrays_.readFromFile(ifile);
    return out;
}

void trainData::priv_readSelfFromFileP(FILE *& ifile, const std::string& filename){
    checkFile(ifile, filename);
    readNested(feature_shapes_, ifile);
    readNested(truth_shapes_, ifile);
    readNested(weight_shapes_, ifile);

    feature_arrays_ .readFromFile(ifile);
    truth_arrays_.readFromFile(ifile);
    weight_arrays_.readFromFile(ifile);
}

namespace {
//adds the first-axis size of every array in 'add' to 'acc'. For ragged arrays also adds the
//total number of elements, which is stored as a negative number at index 1
void addBlockShapes(std::vector<std::vector<int> >& acc, const std::vector<std::vector<int> >& add){
    if(acc.size() != add.size())
        throw std::runtime_error("trainData: appended blocks in the file have different numbers of arrays");
    for(size_t i=0;i<acc.size();i++){
        if(acc.at(i).size() != add.at(i).size() || acc.at(i).size()<1)
            throw std::runtime_error("trainData: appended blocks in the file have different array dimensions");
        acc.at(i).at(0) += add.at(i).at(0);
        if(acc.at(i).size()>1 && (acc.at(i).at(1)<0 || add.at(i).at(1)<0))
            acc.at(i).at(1) += add.at(i).at(1);
    }
}
}

void trainData::readMetaDataFromFile(const std::string& filename){

    FILE *ifile = fopen(filename.data(), "rb");
    checkFile(ifile,filename);

    readNested(feature_shapes_, ifile);
    readNested(truth_shapes_, ifile);
    readNested(weight_shapes_, ifile);

    //read dtypes

    feature_arrays_ .readMetaDataFromFile(ifile);
    truth_arrays_.readMetaDataFromFile(ifile);
    weight_arrays_.readMetaDataFromFile(ifile);

    //further blocks appended with addToFile: add up their sizes
    int ch = getc(ifile);
    while(! feof(ifile)){
        fseek(ifile,-1,SEEK_CUR);
        checkFile(ifile,filename);
        std::vector<std::vector<int> > fs, ts, ws;
        readNested(fs, ifile);
        readNested(ts, ifile);
        readNested(ws, ifile);
        typeContainer skipped;
        skipped.readMetaDataFromFile(ifile);//features
        skipped.readMetaDataFromFile(ifile);//truth
        skipped.readMetaDataFromFile(ifile);//weights
        addBlockShapes(feature_shapes_, fs);
        addBlockShapes(truth_shapes_, ts);
        addBlockShapes(weight_shapes_, ws);
        ch = getc(ifile);
    }
    fclose(ifile);

}

std::vector<int64_t> trainData::getFirstRowsplits()const{

    const std::vector<const typeContainer* > vv = {&feature_arrays_, &truth_arrays_, &weight_arrays_};
    for(const auto& a: vv)
        for (size_t i=0;i<a->size();i++)
            if(a->at(i).rowsplits().size())
                return a->at(i).rowsplits();

    return std::vector<int64_t>();
}

std::vector<std::vector<int64_t>> trainData::getAllRowsplits()const{
    std::vector<std::vector<int64_t>> out;
    const std::vector<const typeContainer* > vv = {&feature_arrays_, &truth_arrays_, &weight_arrays_};
    for(const auto& a: vv){
        for(size_t i=0;i<a->size();i++){
            const auto& rs = a->at(i).rowsplits();
            if(!rs.size()) continue;
            bool found = false;
            for(const auto& existing: out)
                if(existing == rs){ found=true; break; }
            if(!found)
                out.push_back(rs);
        }
    }
    return out;
}

std::vector<std::vector<int64_t>> trainData::readShapesAndRowSplitsFromFile(const std::string& filename){

    FILE *ifile = fopen(filename.data(), "rb");
    checkFile(ifile,filename);

    readNested(feature_shapes_, ifile);
    readNested(truth_shapes_, ifile);
    readNested(weight_shapes_, ifile);

    //one entry per array in file order (features, truth, weights)
    std::vector<std::vector<int64_t>> per_array;
    readRowSplitArray(ifile, per_array); // features
    readRowSplitArray(ifile, per_array); // truth
    readRowSplitArray(ifile, per_array); // weights

    //further blocks appended with addToFile: merge their row splits array by array
    int ch = getc(ifile);
    while(! feof(ifile)){
        fseek(ifile,-1,SEEK_CUR);
        checkFile(ifile,filename);
        std::vector<std::vector<int> > fs, ts, ws;
        readNested(fs, ifile);
        readNested(ts, ifile);
        readNested(ws, ifile);
        addBlockShapes(feature_shapes_, fs);
        addBlockShapes(truth_shapes_, ts);
        addBlockShapes(weight_shapes_, ws);
        std::vector<std::vector<int64_t>> block;
        readRowSplitArray(ifile, block); // features
        readRowSplitArray(ifile, block); // truth
        readRowSplitArray(ifile, block); // weights
        if(block.size() != per_array.size())
            throw std::runtime_error("trainData::readShapesAndRowSplitsFromFile: appended blocks have different numbers of arrays");
        for(size_t i=0;i<per_array.size();i++)
            per_array.at(i) = simpleArrayBase::mergeRowSplits(per_array.at(i), block.at(i));
        ch = getc(ifile);
    }
    fclose(ifile);

    //keep each distinct, non-empty row split vector once
    std::vector<std::vector<int64_t>> all_rowsplits;
    for(const auto& rs: per_array){
        if(!rs.size())
            continue;
        bool found = false;
        for(const auto& existing: all_rowsplits)
            if(existing == rs){ found=true; break; }
        if(!found)
            all_rowsplits.push_back(rs);
    }
    return all_rowsplits;
}

void trainData::clear() {
    feature_arrays_.clear();
    truth_arrays_.clear();
    weight_arrays_.clear();
    updateShapes();
}

void trainData::checkFile(FILE *& ifile, const std::string& filename)const{
    if(!ifile)
        throw std::runtime_error("trainData::readFromFile: file "+filename+" could not be opened.");
    float version = 0;
    io::readFromFile(&version, ifile);
    if(!checkVersionCompatible(version))
        throw std::runtime_error("trainData::readFromFile: wrong format version");

}

void trainData::readRowSplitArray(FILE *& ifile, std::vector<std::vector<int64_t>> &per_array)const{
    size_t size = 0;
    io::readFromFile(&size, ifile);
    for(size_t i=0;i<size;i++)
        per_array.push_back(simpleArrayBase::readRowSplitsFromFileP(ifile, true));
}

std::vector<std::vector<int> > trainData::getShapes(const typeContainer& a)const{
    std::vector<std::vector<int> > out;
    for(size_t i=0;i<a.size();i++)
        out.push_back(a.at(i).shape());
    return out;
}

void trainData::updateShapes(){

    feature_shapes_ = getShapes(feature_arrays_);
    truth_shapes_ = getShapes(truth_arrays_);
    weight_shapes_ = getShapes(weight_arrays_);

}

void trainData::skim(size_t batchelement){
    if(batchelement > nElements())
        throw std::out_of_range("trainData<T>::skim: batch element out of range");
    *this = getSlice(batchelement,batchelement+1);
}


py::list trainData::transferNamesToPyList(const typeContainer& tc)const{
    py::list out;
    for(size_t i=0;i<tc.size();i++){
        auto name = tc.at(i).name();
        if(! name.length()){
            name = std::to_string(i);//set a default name
        }
        out.append(name);
        if(tc.at(i).isRagged())
            out.append(name+"_rowsplits");
    }
    return out;
}

py::list trainData::transferShapesToPyList(const std::vector<std::vector<int> >& vs, const typeContainer& tc)const{
    py::list out;
    for(size_t k=0;k<vs.size();k++){
        const auto& a = vs.at(k);
        //ragged: marked by a negative shape entry, or (empty ragged array, entry is 0) by row splits
        bool isragged = k<tc.size() && tc.at(k).isRagged();
        for(const auto& s: a)
            if(s<0)
                isragged=true;
        py::list nlist;
        for(size_t i = isragged ? 2 : 1; i<a.size(); i++)
            nlist.append(std::abs(a.at(i)));
        out.append(nlist);
        if(isragged){
            py::list rslist;
            rslist.append(1);
            out.append(rslist);
        }
    }
    return out;
}

py::list trainData::transferDTypesToPyList(const typeContainer& tc)const{
    py::list out;
    for(size_t k=0;k<tc.size();k++){
        const auto& a = tc.at(k).shape();

        bool isragged=tc.at(k).isRagged();
        for(size_t i=0;i<a.size();i++){
            if(a.at(i)<0){
                isragged=true;
                break;
            }
        }
        out.append(tc.at(k).dtypeString());
        if(isragged)
            out.append("int64");
    }
    return out;
}


py::list trainData::getTruthRaggedFlags()const{
    py::list out;
    for(size_t k=0;k<truth_shapes_.size();k++){
        const auto& a = truth_shapes_.at(k);
        bool isragged = k<truth_arrays_.size() && truth_arrays_.at(k).isRagged();
        for(const auto & s: a)
            if(s<0){
                isragged=true;
                break;
            }
        if(isragged)
            out.append(true);
        else
            out.append(false);
    }
    return out;
}

py::list trainData::transferToNumpyList(typeContainer& c, bool pad_rowsplits){

    py::list out;
    for(size_t i=0;i<c.size();i++){
        auto& a = c.at(i);
        if(a.isRagged()){
            auto arrt = a.transferToNumpy(pad_rowsplits);//pad row splits
            out.append(arrt[0]);//data
            out.append(arrt[1]);//row splits
        }
        else
            out.append(a.transferToNumpy(false)[0]);
    }
    return out;
}


py::list trainData::transferFeatureListToNumpy(bool padrowsplits){
    return transferToNumpyList(feature_arrays_,padrowsplits);
}

py::list trainData::transferTruthListToNumpy(bool padrowsplits){
    return transferToNumpyList(truth_arrays_,padrowsplits);
}

py::list trainData::transferWeightListToNumpy(bool padrowsplits){
    return transferToNumpyList(weight_arrays_,padrowsplits);
 }

}//ns
