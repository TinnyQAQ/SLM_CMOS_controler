function cmos_bridge
base = getenv('CMOS_TEMP');
file = getenv('CMOS_FILE');
[folder, name] = fileparts(file);
addpath(folder, '-begin');
fn = getenv('CMOS_FN');
assert(strcmp(name,fn) && strcmpi(which(fn),file),'MATLAB function path mismatch');
send(base,'ready','ok');
while ~isfile(fullfile(base,'stop'))
    job = fullfile(base,'go');
    if ~isfile(job)
        pause(0.005);
        continue
    end
    try
        spec = split(strtrim(fileread(job)));
        delete(job);
        n = str2double(spec{1}); h = str2double(spec{2}); w = str2double(spec{3});
        f = fopen(fullfile(base,'in.bin'),'rb','ieee-le');
        a = fread(f, n*h*w, ['*' spec{4}]);
        fclose(f);
        a = permute(reshape(a,w,h,n),[2 1 3]);
        t = tic;
        b = feval(fn,a);
        elapsed = toc(t)*1000;
        assert((isnumeric(b)||islogical(b)) && isreal(b) && ismatrix(b) && ~isempty(b) && ~issparse(b),'Expected dense real 2D matrix');
        if islogical(b), b=uint8(b); end
        f = fopen(fullfile(base,'out.bin'),'wb','ieee-le');
        k = fwrite(f,b.',class(b)); fclose(f);
        assert(k==numel(b),'Incomplete MATLAB output');
        send(base,'done',sprintf('%d %d %s %.6f',size(b,1),size(b,2),class(b),elapsed));
    catch e
        send(base,'error',getReport(e,'basic','hyperlinks','off'));
    end
end
end

function send(base,key,msg)
f = fopen(fullfile(base,'pending'),'w','n','UTF-8');
fprintf(f,'%s',msg); fclose(f);
movefile(fullfile(base,'pending'),fullfile(base,key));
end
